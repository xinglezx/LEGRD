import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, global_max_pool, GATConv, GCNConv, BatchNorm as GraphBatchNorm
from torch_geometric.data import Data, Batch
import numpy as np
import json
import os
from typing import Optional, Tuple

try:
    import torch_scatter
    def global_sum_pool(x, batch, size=None):
        if size is None:
            size = int(batch.max()) + 1
        return torch_scatter.scatter(x, batch, dim=0, dim_size=size, reduce='sum')
except ImportError:
    def global_sum_pool(x, batch, size=None):
        if size is None:
            size = int(batch.max()) + 1
        result = torch.zeros(size, x.size(1), device=x.device)
        for i in range(size):
            result[i] = x[batch == i].sum(dim=0)
        return result

from .gnn_reward_model import LLMGraphBuilder
from .chat_with_deepseek import callgpt_for_graph
from .prompt_template import Task_descriptions


class EnhancedGraphLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, use_gat: bool = True, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.use_gat = use_gat
        
        if use_gat:
            self.conv = GATConv(
                in_channels=in_dim,
                out_channels=out_dim // heads,
                heads=heads,
                concat=True,
                dropout=dropout,
                add_self_loops=True,
                edge_dim=edge_dim if edge_dim > 0 else None,
            )
        else:
            self.conv = GCNConv(
                in_channels=in_dim,
                out_channels=out_dim,
                add_self_loops=True,
                normalize=True,
            )
        
        self.norm = GraphBatchNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        
        if in_dim != out_dim:
            self.residual = nn.Linear(in_dim, out_dim)
        else:
            self.residual = nn.Identity()
    
    def forward(self, x, edge_index, edge_attr=None):
        if self.use_gat:
            out = self.conv(x, edge_index, edge_attr)
        else:
            out = self.conv(x, edge_index)
        
        out = self.norm(out)
        out = F.gelu(out)
        out = self.dropout(out)
        
        res = self.residual(x)
        return out + res


class MultiScaleGraphConv(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, num_layers: int = 3, use_gat: bool = True):
        super().__init__()
        self.layers = nn.ModuleList()
        
        self.layers.append(EnhancedGraphLayer(node_dim, hidden_dim, edge_dim, use_gat))
        
        for _ in range(num_layers - 1):
            self.layers.append(EnhancedGraphLayer(hidden_dim, hidden_dim, edge_dim, use_gat))
    
    def forward(self, x, edge_index, edge_attr=None):
        for layer in self.layers:
            x = layer(x, edge_index, edge_attr)
        return x


class GNN_Based_Reward_Model(nn.Module):
    def __init__(self, input_dim, output_dim=1, hidden_dim=256, device='cuda', graph_definition_path=None,
                 env_name='HalfCheetah-v4', version=None, enable_self_verification=True, gat_layers=3, gat_heads=4, dropout=0.2, use_gat=True):
        super().__init__()
        self.device = device
        self.input_dim = input_dim
        self.env_name = env_name
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout
        self.gat_layers = gat_layers
        self.gat_heads = gat_heads
        self.use_gat = use_gat

        graph_dir = 'graph_definitions'
        os.makedirs(graph_dir, exist_ok=True)
        default_graph_path = os.path.join(graph_dir, f'{env_name}_graph.json')

        if graph_definition_path and os.path.exists(graph_definition_path):
            print(f"加载图结构定义: {graph_definition_path}")
            with open(graph_definition_path, 'r') as f:
                self.graph_definition = json.load(f)
        elif os.path.exists(default_graph_path):
            print(f"加载环境 {env_name} 的默认图结构定义: {default_graph_path}")
            with open(default_graph_path, 'r') as f:
                self.graph_definition = json.load(f)
        else:
            print(f"使用LLM生成环境 {env_name} 的图结构定义...")
            if env_name in Task_descriptions:
                task_description = Task_descriptions[env_name]
            else:
                task_description = f"{env_name}环境的默认任务描述"

            self.graph_definition = callgpt_for_graph(
                map_name=env_name,
                save_dir=graph_dir
            )

            if not self.graph_definition:
                raise ValueError("无法生成图结构定义，请检查LLM连接或重试")

            with open(default_graph_path, 'w', encoding='utf-8') as f:
                json.dump(self.graph_definition, f, ensure_ascii=False, indent=2)

            self._try_visualize_graph_structure(self.graph_definition, env_name, graph_dir)

        self.graph_builder = LLMGraphBuilder(self.graph_definition)

        sample_state = torch.zeros(input_dim, device=self.device)
        sample_action = torch.zeros(input_dim // 3, device=self.device)

        try:
            sample_graph = self.graph_builder.state_to_graph(sample_state, sample_action)
            self.node_dim = sample_graph.x.shape[1]
            self.edge_dim = sample_graph.edge_attr.shape[1] if hasattr(sample_graph, 'edge_attr') and sample_graph.edge_attr is not None else 1
            self.num_nodes = len(self.graph_definition.get('node_definitions', []))

            print(f"GNN初始化: 节点数={self.num_nodes}, 节点特征维度={self.node_dim}, 边特征维度={self.edge_dim}")
        except Exception as e:
            print(f"计算图维度时出错: {e}")
            raise ValueError("无法从图结构计算维度，请检查图结构定义")

        self.node_encoder = nn.Sequential(
            nn.Linear(self.node_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.edge_encoder = nn.Sequential(
            nn.Linear(self.edge_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )

        self.gat = MultiScaleGraphConv(
            node_dim=64,
            edge_dim=32,
            hidden_dim=64,
            num_layers=gat_layers,
            use_gat=self.use_gat
        )

        self.graph_pooling = {
            'mean': global_mean_pool,
            'max': global_max_pool,
            'sum': global_sum_pool
        }
        
        self.pool_attention = nn.Sequential(
            nn.Linear(64 * 3, 64),
            nn.GELU(),
            nn.Linear(64, 3),
            nn.Softmax(dim=-1)
        )

        self.reward_head = nn.Sequential(
            nn.Linear(64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            
            nn.Linear(64, output_dim)
        )

        self.apply(self._init_weights)
        self.to(device)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _convert_to_graph_data(self, states, actions=None):
        is_3d = len(states.shape) == 3
        states = states.to(self.device)

        if actions is not None:
            actions = actions.to(self.device)

        if is_3d:
            batch_size, seq_len, state_dim = states.shape
            states_flat = states.view(-1, state_dim)
            if actions is not None:
                actions_flat = actions.view(-1, actions.shape[2])
            else:
                actions_flat = None
            num_samples = batch_size * seq_len
        else:
            batch_size, state_dim = states.shape
            states_flat = states
            actions_flat = actions
            num_samples = batch_size
            seq_len = 1

        try:
            batch_graph = self.graph_builder.state_to_graph(states_flat, actions_flat)
            batch_graph = batch_graph.to(self.device)

            expected_nodes = num_samples * self.num_nodes
            if batch_graph.x.shape[0] != expected_nodes:
                print(f"警告: 节点数不匹配! 实际: {batch_graph.x.shape[0]}, 预期: {expected_nodes}")

            return batch_graph, is_3d, batch_size, seq_len

        except Exception as e:
            print(f"创建批处理图时出错: {e}")
            print(f"States shape: {states.shape}")
            print(f"Actions shape: {actions.shape if actions is not None else 'None'}")
            raise

    def forward(self, states, actions=None):
        batch_graph, is_3d, batch_size, seq_len = self._convert_to_graph_data(states, actions)
        num_samples = batch_size * seq_len

        try:
            node_features = batch_graph.x.to(self.device)
            edge_index = batch_graph.edge_index.to(self.device)
            
            if not hasattr(batch_graph, 'batch'):
                batch_graph.batch = torch.cat([torch.full((self.num_nodes,), i, device=self.device)
                                               for i in range(num_samples)], dim=0)
            
            actual_node_dim = node_features.shape[1]
            if actual_node_dim != self.node_dim:
                self.node_dim = actual_node_dim
                self.node_encoder = nn.Sequential(
                    nn.Linear(self.node_dim, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Dropout(self.dropout_rate),
                    
                    nn.Linear(256, 128),
                    nn.LayerNorm(128),
                    nn.GELU(),
                    nn.Dropout(self.dropout_rate),
                    
                    nn.Linear(128, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                ).to(self.device)
            node_embeddings = self.node_encoder(node_features)

            edge_embeddings = None
            if hasattr(batch_graph,
                       'edge_attr') and batch_graph.edge_attr is not None and batch_graph.edge_attr.numel() > 0:
                edge_attr = batch_graph.edge_attr.to(self.device)
                actual_edge_dim = edge_attr.shape[1]
                if actual_edge_dim != self.edge_dim:
                    self.edge_dim = actual_edge_dim
                    self.edge_encoder = nn.Sequential(
                        nn.Linear(self.edge_dim, 64),
                        nn.LayerNorm(64),
                        nn.GELU(),
                        nn.Dropout(self.dropout_rate),
                        
                        nn.Linear(64, 32),
                        nn.LayerNorm(32),
                        nn.GELU(),
                    ).to(self.device)
                edge_embeddings = self.edge_encoder(edge_attr)

            gat_output = self.gat(node_embeddings, edge_index, edge_embeddings)
            
            batch = batch_graph.batch
            
            pooled_features = []
            for pool_name, pool_fn in self.graph_pooling.items():
                pooled = pool_fn(gat_output, batch)
                pooled_features.append(pooled)
            
            pooled_concat = torch.cat(pooled_features, dim=-1)
            
            weights = self.pool_attention(pooled_concat)
            
            pooled_tensor = torch.stack(pooled_features, dim=1)
            weights = weights.unsqueeze(2)
            graph_embedding = (weights * pooled_tensor).sum(dim=1)

            output = self.reward_head(graph_embedding)

            if is_3d:
                output = output.view(batch_size, seq_len, -1)
            else:
                output = output.view(batch_size, -1)

            return output

        except Exception as e:
            print(f"GNN前向传播时出错: {e}")
            print("检查图结构定义和输入数据")
            raise

    def _try_visualize_graph_structure(self, graph_definition, env_name, output_dir):
        try:
            import networkx as nx
            import matplotlib.pyplot as plt

            G = nx.DiGraph()

            node_labels = {}
            for node in graph_definition['node_definitions']:
                node_name = node['node_name']
                G.add_node(node_name)
                node_labels[node_name] = node_name

            for edge in graph_definition['edge_definitions']:
                from_node = edge['from_node']
                to_node = edge['to_node']
                G.add_edge(from_node, to_node)

            plt.figure(figsize=(10, 6))
            pos = nx.spring_layout(G, k=1.0, iterations=50)

            nx.draw_networkx_nodes(G, pos, node_size=500, node_color='#7f7fff', alpha=0.8)
            nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=10)

            nx.draw_networkx_edges(G, pos, width=1.0, alpha=0.8, edge_color='#888888')

            plt.title(f'{env_name} 环境的图结构', fontsize=14)
            plt.axis('off')
            plt.tight_layout()

            image_path = os.path.join(output_dir, f'{env_name}_graph_visualization.png')
            plt.savefig(image_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"图结构可视化已保存到 {image_path}")
        except ImportError:
            print("警告: 无法导入networkx或matplotlib，跳过图结构可视化")
        except Exception as e:
            print(f"警告: 图结构可视化失败: {e}")


def GNN_Reward_Model(input_dim, output_dim=1, n_layers=3, hidden_dim=256, device='cuda', graph_definition_path=None,
                     env_name='HalfCheetah-v4', use_gat=True):
    return GNN_Based_Reward_Model(input_dim, output_dim, hidden_dim, device, graph_definition_path, env_name, 
                                  gat_layers=n_layers, use_gat=use_gat)
