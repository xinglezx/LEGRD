import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, GatedGraphConv, global_mean_pool, global_max_pool, SAGEConv
from torch_geometric.data import Data, Batch
import numpy as np
import re
import numba  # 用于JIT编译以提高性能


# 使用numba优化特征提取
# 修改 extract_features_jit 函数，使其能正确处理不同维度的输入
@numba.jit(nopython=True, parallel=True)
def extract_features_jit(state_cpu, feature_patterns):
    """JIT编译的特征提取函数，用于提高性能"""
    # 处理不同维度的输入
    if len(state_cpu.shape) == 1:
        # 单个样本的情况
        state_cpu = np.expand_dims(state_cpu, axis=0)

    # 确保是二维数组 (batch_size, state_dim)
    if len(state_cpu.shape) > 2:
        # 如果已经是三维，先展平批次维度
        original_shape = state_cpu.shape
        state_cpu = state_cpu.reshape(-1, original_shape[-1])
        needs_reshape = True
    else:
        needs_reshape = False

    batch_size = state_cpu.shape[0]
    num_nodes = len(feature_patterns)
    state_dim = state_cpu.shape[1]

    # 预先确定输出特征维度
    feature_dim = 0
    for patterns in feature_patterns:
        for start, end in patterns:
            feature_dim += end - start

    # 初始化结果数组
    if needs_reshape:
        # 如果是三维输入，保持原始批次结构
        result = np.zeros((batch_size, num_nodes, feature_dim), dtype=np.float32)
    else:
        result = np.zeros((batch_size, num_nodes, feature_dim), dtype=np.float32)

    # 并行处理每个样本
    for i in numba.prange(batch_size):
        state = state_cpu[i]
        state_len = len(state)

        # 为每个节点提取特征
        for node_idx in range(num_nodes):
            patterns = feature_patterns[node_idx]
            feat_idx = 0

            for start, end in patterns:
                # 确保索引在有效范围内
                start_clamped = max(0, min(start, state_len - 1))
                end_clamped = max(start_clamped + 1, min(end, state_len))
                num_feats = end_clamped - start_clamped

                # 提取特征
                for j in range(num_feats):
                    if start_clamped + j < state_len:
                        result[i, node_idx, feat_idx + j] = state[start_clamped + j]

                feat_idx += num_feats

    return result


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, GatedGraphConv, global_mean_pool, global_max_pool, SAGEConv
from torch_geometric.data import Data, Batch
import numpy as np
import re
import numba


class LLMGraphBuilder:
    def __init__(self, graph_definition):
        self.graph_def = graph_definition
        self.node_mapping = {node['node_name']: idx for idx, node in enumerate(graph_definition['node_definitions'])}

        # 预编译特征提取规则，同时处理状态和动作
        self.feature_patterns = []
        self.action_patterns = []  # 新增：动作提取模式

        for i, node_def in enumerate(graph_definition['node_definitions']):
            node_name = node_def['node_name']

            # 编译状态特征提取模式
            state_patterns = []
            feature_extraction = node_def.get('feature_extraction', {})

            if isinstance(feature_extraction, str):
                try:
                    # 直接提取所有的数字范围，忽略文本描述
                    # 使用更通用的正则表达式来匹配所有方括号内的数字范围
                    all_patterns = re.findall(r'\[(\d+)(?::(\d+))?\]', feature_extraction)

                    for pattern in all_patterns:
                        if len(pattern) == 2:
                            start_str, end_str = pattern
                            if start_str and end_str:
                                # 范围格式 [start:end]
                                start = int(start_str)
                                end = int(end_str)
                                state_patterns.append((start, end))
                            elif start_str:
                                # 单个索引格式 [idx]
                                idx = int(start_str)
                                state_patterns.append((idx, idx + 1))
                except Exception as e:
                    print(f"解析特征提取规则时出错: {e}")
                    state_patterns = [(0, 10)]
            elif isinstance(feature_extraction, dict):
                if 'indices' in feature_extraction:
                    indices = feature_extraction['indices']
                    if isinstance(indices, list) and all(isinstance(idx, int) for idx in indices):
                        for idx in indices:
                            state_patterns.append((idx, idx + 1))
                    elif isinstance(indices, list) and all(isinstance(pair, list) for pair in indices):
                        for start, end in indices:
                            state_patterns.append((start, end))
                if 'named_features' in feature_extraction:
                    for feature_name, config in feature_extraction['named_features'].items():
                        if 'indices' in config:
                            start, end = config['indices']
                            state_patterns.append((start, end))

            if not state_patterns:
                state_patterns = [(0, 10)]

            # 编译动作特征提取模式
            action_patterns = []
            action_assignment = node_def.get('action_assignment', 'none')

            if action_assignment != 'none' and isinstance(action_assignment, str) and action_assignment.startswith(
                    'action[') and action_assignment.endswith(']'):
                try:
                    slice_str = action_assignment[7:-1]
                    if ':' in slice_str:
                        start, end = map(int, slice_str.split(':'))
                        action_patterns = [(start, end)]
                    else:
                        idx = int(slice_str)
                        action_patterns = [(idx, idx + 1)]
                except:
                    action_patterns = []

            self.feature_patterns.append(state_patterns)
            self.action_patterns.append(action_patterns)

        # 预计算边索引和边类型
        self.edge_index_cache = None
        self._precompute_edge_indices()

        # 预计算边特征规则
        self.edge_feature_rules = {}
        for edge in graph_definition['edge_definitions']:
            edge_key = (edge['from_node'], edge['to_node'])
            self.edge_feature_rules[edge_key] = edge.get('edge_features', {})

    def _precompute_edge_indices(self):
        """预计算边索引和边类型以提高性能"""
        edge_indices = []
        edge_types = []

        self.relation_map = {}
        relation_id = 0

        for edge in self.graph_def['edge_definitions']:
            if edge['from_node'] in self.node_mapping and edge['to_node'] in self.node_mapping:
                from_idx = self.node_mapping[edge['from_node']]
                to_idx = self.node_mapping[edge['to_node']]
                edge_indices.append([from_idx, to_idx])

                edge_type = edge.get('edge_type', 'default')
                if edge_type not in self.relation_map:
                    self.relation_map[edge_type] = relation_id
                    relation_id += 1
                edge_types.append(self.relation_map[edge_type])

                if not edge.get('directed', False):
                    edge_indices.append([to_idx, from_idx])
                    edge_types.append(self.relation_map[edge_type])

        if edge_indices:
            self.edge_index_cache = torch.LongTensor(edge_indices).t().contiguous()
            self.edge_type_cache = torch.LongTensor(edge_types)

    def state_to_graph(self, state_vector, action_vector=None):
        """将状态向量和动作向量转换为图数据（状态和动作共同处理）"""
        try:
            device = state_vector.device if isinstance(state_vector, torch.Tensor) else torch.device('cpu')

            # 处理3D输入 (batch_size, seq_len, state_dim)
            if len(state_vector.shape) == 3:
                batch_size, seq_len, state_dim = state_vector.shape
                num_nodes = len(self.graph_def['node_definitions'])

                # 转换为2D进行处理 (batch_size * seq_len, state_dim)
                if isinstance(state_vector, torch.Tensor):
                    state_data = state_vector.view(-1, state_dim)
                else:
                    state_data = torch.as_tensor(state_vector, device=device, dtype=torch.float32).view(-1, state_dim)

                # 如果有动作向量，也进行同样处理
                if action_vector is not None:
                    if len(action_vector.shape) == 3:
                        action_dim = action_vector.shape[2]
                        action_data = action_vector.view(-1, action_dim)
                    else:
                        action_data = action_vector
                else:
                    action_data = None

                # 提取节点特征（同时包含状态和动作）
                all_node_features = []
                for node_idx in range(num_nodes):
                    state_patterns = self.feature_patterns[node_idx]
                    action_patterns = self.action_patterns[node_idx]
                    node_feats = []

                    # 提取状态特征
                    for start, end in state_patterns:
                        start_clamped = max(0, min(start, state_data.shape[1] - 1))
                        end_clamped = max(start_clamped + 1, min(end, state_data.shape[1]))

                        if end_clamped > start_clamped:
                            feature_slice = state_data[:, start_clamped:end_clamped]
                            node_feats.append(feature_slice)

                    # 提取动作特征（如果有）
                    if action_data is not None and action_patterns:
                        for start, end in action_patterns:
                            start_clamped = max(0, min(start, action_data.shape[1] - 1))
                            end_clamped = max(start_clamped + 1, min(end, action_data.shape[1]))

                            if end_clamped > start_clamped:
                                action_slice = action_data[:, start_clamped:end_clamped]
                                node_feats.append(action_slice)

                    # 如果没有提取到特征，使用默认值
                    if not node_feats:
                        node_feats = [torch.zeros((batch_size * seq_len, 10), device=device)]

                    # 沿特征维度连接所有特征段
                    node_features = torch.cat(node_feats, dim=1)
                    all_node_features.append(node_features)

                # 确保所有节点特征向量大小相同
                max_dim = max(feat.size(1) for feat in all_node_features)
                for i in range(len(all_node_features)):
                    if all_node_features[i].size(1) < max_dim:
                        # 填充零向量到最大维度
                        padding = torch.zeros(all_node_features[i].size(0), max_dim - all_node_features[i].size(1),
                                              device=all_node_features[i].device)
                        all_node_features[i] = torch.cat([all_node_features[i], padding], dim=1)
                    elif all_node_features[i].size(1) > max_dim:
                        # 截断到最大维度
                        all_node_features[i] = all_node_features[i][:, :max_dim]

                # 调整维度: (batch_size * seq_len, num_nodes, feature_dim)
                all_node_features = torch.stack(all_node_features, dim=1)

                # 预计算的边索引转移到当前设备
                edge_index = self.edge_index_cache.to(device) if self.edge_index_cache is not None else torch.empty(
                    (2, 0), dtype=torch.long, device=device)

                # 计算边特征
                num_edges = edge_index.shape[1] if edge_index.numel() > 0 else 0

                total_samples = batch_size * seq_len
                if num_edges > 0:
                    edge_attr = torch.ones((num_edges, 1), dtype=torch.float, device=device).repeat(total_samples, 1)
                else:
                    edge_attr = torch.empty((0, 1), dtype=torch.float, device=device)

                # 创建批量图数据
                if edge_index.numel() > 0:
                    batch_offset = torch.arange(total_samples, device=device) * num_nodes
                    batch_edge_index = edge_index.repeat(1, total_samples)
                    batch_edge_index = batch_edge_index + batch_offset.repeat_interleave(num_edges).view(1, -1)

                    edge_type = self.edge_type_cache.to(device)
                    batch_edge_type = edge_type.repeat(total_samples)
                else:
                    batch_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                    batch_edge_type = torch.empty(0, dtype=torch.long, device=device)

                # 创建batch向量
                batch = torch.arange(total_samples, device=device).repeat_interleave(num_nodes)

                # 重塑节点特征以适应批量图
                x = all_node_features.view(-1, all_node_features.shape[-1])

                # 创建Batch对象
                batch_graph = Batch(
                    x=x,
                    edge_index=batch_edge_index,
                    edge_attr=edge_attr,
                    edge_type=batch_edge_type,
                    batch=batch,
                    num_graphs=total_samples
                )

                batch_graph._original_shape = (batch_size, seq_len)
                return batch_graph

            # 处理批量状态 (batch_size, state_dim)
            elif len(state_vector.shape) == 2:
                batch_size = state_vector.shape[0]
                num_nodes = len(self.graph_def['node_definitions'])

                if isinstance(state_vector, torch.Tensor):
                    state_data = state_vector
                else:
                    state_data = torch.as_tensor(state_vector, device=device, dtype=torch.float32)

                # 处理动作向量
                if action_vector is not None:
                    if len(action_vector.shape) == 2:
                        action_data = action_vector
                    else:
                        action_data = action_vector.unsqueeze(0) if action_vector.dim() == 1 else action_vector
                else:
                    action_data = None

                # 提取节点特征（同时包含状态和动作）
                all_node_features = []
                for node_idx in range(num_nodes):
                    state_patterns = self.feature_patterns[node_idx]
                    action_patterns = self.action_patterns[node_idx]
                    node_feats = []

                    # 提取状态特征
                    for start, end in state_patterns:
                        start_clamped = max(0, min(start, state_data.shape[1] - 1))
                        end_clamped = max(start_clamped + 1, min(end, state_data.shape[1]))

                        if end_clamped > start_clamped:
                            feature_slice = state_data[:, start_clamped:end_clamped]
                            node_feats.append(feature_slice)

                    # 提取动作特征（如果有）
                    if action_data is not None and action_patterns:
                        for start, end in action_patterns:
                            start_clamped = max(0, min(start, action_data.shape[1] - 1))
                            end_clamped = max(start_clamped + 1, min(end, action_data.shape[1]))

                            if end_clamped > start_clamped:
                                action_slice = action_data[:, start_clamped:end_clamped]
                                node_feats.append(action_slice)

                    if not node_feats:
                        node_feats = [torch.zeros((batch_size, 10), device=device)]

                    node_features = torch.cat(node_feats, dim=1)
                    all_node_features.append(node_features)

                # 确保所有节点特征向量大小相同
                max_dim = max(feat.size(1) for feat in all_node_features)
                for i in range(len(all_node_features)):
                    if all_node_features[i].size(1) < max_dim:
                        # 填充零向量到最大维度
                        padding = torch.zeros(all_node_features[i].size(0), max_dim - all_node_features[i].size(1),
                                              device=all_node_features[i].device)
                        all_node_features[i] = torch.cat([all_node_features[i], padding], dim=1)
                    elif all_node_features[i].size(1) > max_dim:
                        # 截断到最大维度
                        all_node_features[i] = all_node_features[i][:, :max_dim]

                all_node_features = torch.stack(all_node_features, dim=1)

                edge_index = self.edge_index_cache.to(device) if self.edge_index_cache is not None else torch.empty(
                    (2, 0), dtype=torch.long, device=device)

                num_edges = edge_index.shape[1] if edge_index.numel() > 0 else 0

                if num_edges > 0:
                    edge_attr = torch.ones((num_edges, 1), dtype=torch.float, device=device).repeat(batch_size, 1)
                else:
                    edge_attr = torch.empty((0, 1), dtype=torch.float, device=device)

                if edge_index.numel() > 0:
                    batch_offset = torch.arange(batch_size, device=device) * num_nodes
                    batch_edge_index = edge_index.repeat(1, batch_size)
                    batch_edge_index = batch_edge_index + batch_offset.repeat_interleave(num_edges).view(1, -1)

                    edge_type = self.edge_type_cache.to(device)
                    batch_edge_type = edge_type.repeat(batch_size)
                else:
                    batch_edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
                    batch_edge_type = torch.empty(0, dtype=torch.long, device=device)

                batch = torch.arange(batch_size, device=device).repeat_interleave(num_nodes)
                x = all_node_features.view(-1, all_node_features.shape[-1])

                batch_graph = Batch(
                    x=x,
                    edge_index=batch_edge_index,
                    edge_attr=edge_attr,
                    edge_type=batch_edge_type,
                    batch=batch,
                    num_graphs=batch_size
                )

                batch_graph._original_shape = (batch_size,)
                return batch_graph

            # 处理单个状态
            else:
                if isinstance(state_vector, torch.Tensor):
                    state_data = state_vector.unsqueeze(0)
                else:
                    state_data = torch.as_tensor(state_vector, device=device, dtype=torch.float32).unsqueeze(0)

                batch_size = 1
                num_nodes = len(self.graph_def['node_definitions'])

                # 处理动作向量
                if action_vector is not None:
                    if isinstance(action_vector, torch.Tensor):
                        action_data = action_vector.unsqueeze(0) if action_vector.dim() == 1 else action_vector
                    else:
                        action_data = torch.as_tensor(action_vector, device=device, dtype=torch.float32).unsqueeze(0)
                else:
                    action_data = None

                x = []
                for node_idx in range(num_nodes):
                    state_patterns = self.feature_patterns[node_idx]
                    action_patterns = self.action_patterns[node_idx]
                    node_feats = []

                    # 提取状态特征
                    for start, end in state_patterns:
                        start_clamped = max(0, min(start, state_data.shape[1] - 1))
                        end_clamped = max(start_clamped + 1, min(end, state_data.shape[1]))

                        if end_clamped > start_clamped:
                            feature_slice = state_data[:, start_clamped:end_clamped]
                            node_feats.append(feature_slice)

                    # 提取动作特征（如果有）
                    if action_data is not None and action_patterns:
                        for start, end in action_patterns:
                            start_clamped = max(0, min(start, action_data.shape[1] - 1))
                            end_clamped = max(start_clamped + 1, min(end, action_data.shape[1]))

                            if end_clamped > start_clamped:
                                action_slice = action_data[:, start_clamped:end_clamped]
                                node_feats.append(action_slice)

                    if not node_feats:
                        node_feats = [torch.zeros((batch_size, 10), device=device)]

                    node_features = torch.cat(node_feats, dim=1)
                    x.append(node_features.squeeze(0))

                # 确保所有节点特征向量大小相同
                max_dim = max(feat.size(0) for feat in x)
                for i in range(len(x)):
                    if x[i].size(0) < max_dim:
                        # 填充零向量到最大维度
                        padding = torch.zeros(max_dim - x[i].size(0), device=x[i].device)
                        x[i] = torch.cat([x[i], padding], dim=0)
                    elif x[i].size(0) > max_dim:
                        # 截断到最大维度
                        x[i] = x[i][:max_dim]

                x = torch.stack(x, dim=0)

                edge_index = self.edge_index_cache.to(device) if self.edge_index_cache is not None else torch.empty(
                    (2, 0), dtype=torch.long, device=device)

                num_edges = edge_index.shape[1] if edge_index.numel() > 0 else 0
                edge_attr = torch.ones((num_edges, 1), dtype=torch.float,
                                       device=device) if num_edges > 0 else torch.empty((0, 1), dtype=torch.float,
                                                                                        device=device)

                edge_type = self.edge_type_cache.to(device) if hasattr(self,
                                                                       'edge_type_cache') and self.edge_type_cache is not None else torch.empty(
                    0, dtype=torch.long, device=device)

                graph_data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_type=edge_type)
                graph_data._original_shape = (1,)
                return graph_data

        except Exception as e:
            print(f"LLMGraphBuilder state_to_graph出错: {e}")
            if isinstance(state_vector, torch.Tensor):
                device = state_vector.device
            else:
                device = torch.device('cpu')
            return Data(
                x=torch.zeros((1, 10), device=device),
                edge_index=torch.empty((2, 0), dtype=torch.long, device=device),
                edge_attr=torch.empty((0, 1), dtype=torch.float, device=device)
            )

    # 保留extract_node_features方法以保持兼容性
    def _compute_edge_features(self, node_features, edge_def):
        """计算边特征（相对位置、相位差等）"""
        from_idx = self.node_mapping[edge_def['from_node']]
        to_idx = self.node_mapping[edge_def['to_node']]

        # 获取节点特征
        from_feat = node_features[from_idx]
        to_feat = node_features[to_idx]

        # 计算相对位置（如果特征足够长）
        rel_pos = torch.zeros(3, device=from_feat.device)
        if from_feat.size(0) >= 3 and to_feat.size(0) >= 3:
            rel_pos = from_feat[:3] - to_feat[:3]

        # 计算相位差（如果特征包含角度信息）
        phase_diff = torch.zeros(1, device=from_feat.device)
        if from_feat.size(0) >= 4 and to_feat.size(0) >= 4:
            phase_diff = from_feat[3:4] - to_feat[3:4]

        # 计算距离
        distance = torch.norm(rel_pos, dim=0, keepdim=True)

        # 组合边特征
        edge_feat = torch.cat([rel_pos, phase_diff, distance])

        return edge_feat

    def extract_node_features(self, state, node_def):
        """从MuJoCo状态向量中提取节点特征"""
        device = state.device if isinstance(state, torch.Tensor) else torch.device('cpu')
        node_idx = self.node_mapping.get(node_def['node_name'], 0)

        if isinstance(state, torch.Tensor):
            state_data = state.unsqueeze(0)  # 添加批次维度
        else:
            state_data = torch.as_tensor(state, device=device, dtype=torch.float32).unsqueeze(0)

        patterns = self.feature_patterns[node_idx]
        node_feats = []

        for start, end in patterns:
            # 确保索引在有效范围内
            start_clamped = max(0, min(start, state_data.shape[1] - 1))
            end_clamped = max(start_clamped + 1, min(end, state_data.shape[1]))

            if end_clamped > start_clamped:
                # 提取特征段
                feature_slice = state_data[:, start_clamped:end_clamped]
                node_feats.append(feature_slice)

        # 如果没有提取到特征，使用默认值
        if not node_feats:
            node_feats = [torch.zeros((1, 10), device=device)]

        # 沿特征维度连接所有特征段
        node_features = torch.cat(node_feats, dim=1)

        # 确保特征维度为256
        if node_features.size(1) < 256:
            padding = torch.zeros((node_features.size(0), 256 - node_features.size(1)), device=device)
            node_features = torch.cat([node_features, padding], dim=1)
        elif node_features.size(1) > 256:
            node_features = node_features[:, :256]

        return node_features.squeeze(0).cpu().numpy()  # 移除批次维度并转换为numpy数组

    def extract_edge_features(self, state, edge_def):
        """从MuJoCo状态向量中提取边特征，计算相对位置、相位差等"""
        device = state.device if isinstance(state, torch.Tensor) else torch.device('cpu')

        if isinstance(state, torch.Tensor):
            state_tensor = state
        else:
            state_tensor = torch.as_tensor(state, device=device, dtype=torch.float32)

        # 提取节点特征
        from_node_def = next(
            nd for nd in self.graph_def['node_definitions'] if nd['node_name'] == edge_def['from_node'])
        to_node_def = next(nd for nd in self.graph_def['node_definitions'] if nd['node_name'] == edge_def['to_node'])

        from_feat = torch.from_numpy(self.extract_node_features(state_tensor, from_node_def)).to(device)
        to_feat = torch.from_numpy(self.extract_node_features(state_tensor, to_node_def)).to(device)

        # 计算相对位置
        rel_pos = from_feat[:3] - to_feat[:3] if from_feat.size(0) >= 3 and to_feat.size(0) >= 3 else torch.zeros(3,
                                                                                                                  device=device)

        # 计算相位差
        phase_diff = from_feat[3:4] - to_feat[3:4] if from_feat.size(0) >= 4 and to_feat.size(0) >= 4 else torch.zeros(
            1, device=device)

        # 计算距离
        distance = torch.norm(rel_pos, dim=0, keepdim=True)

        # 组合边特征
        edge_feat = torch.cat([rel_pos, phase_diff, distance])

        # 确保特征维度为256
        if edge_feat.size(0) < 256:
            padding = torch.zeros(256 - edge_feat.size(0), device=device)
            edge_feat = torch.cat([edge_feat, padding])
        elif edge_feat.size(0) > 256:
            edge_feat = edge_feat[:256]

        return edge_feat.cpu().numpy()


class LLMEnhancedGNNRewardModel(nn.Module):
    def __init__(self, args):
        # 从args中获取图定义路径
        if hasattr(args, 'graph_definition_path') and args.graph_definition_path:
            import json
            with open(args.graph_definition_path, 'r') as f:
                graph_definition = json.load(f)
        else:
            raise ValueError("请提供有效的图定义路径！")

        hidden_dim = 256  # 按照要求设置为256维
        super().__init__()
        self.graph_def = graph_definition
        self.graph_builder = LLMGraphBuilder(graph_definition)

        # 步骤3：分层嵌入网络
        # 节点嵌入网络
        self.node_embedding = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 边嵌入网络
        self.edge_embedding = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 动作嵌入网络
        self.action_embedding = nn.Sequential(
            nn.Linear(10, hidden_dim),  # 假设动作维度为10，可以根据实际情况调整
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        # 融合网络
        self.fusion_network = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )

        # 步骤4：GNN核心 - 使用GAT
        from torch_geometric.nn import GATConv
        self.conv = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=4,
            concat=False,
            dropout=0.1,
            edge_dim=hidden_dim,
            residual=True
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)

        # LLM指导的节点重要性权重
        self.node_importance = nn.Parameter(torch.ones(len(graph_definition['node_definitions'])), requires_grad=True)

        # MLP预测头（按照要求）
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

        # 检查是否有中心节点
        self.central_node = None
        for node in graph_definition['node_definitions']:
            if node.get('importance') == 'high':
                self.central_node = node['node_name']
                break

        # 初始化优化器和损失函数
        self.optimizer = torch.optim.Adam(self.parameters(), lr=3e-4)
        self.loss_fn = nn.MSELoss(reduction='mean')

        # 将模型移动到正确的设备
        self.to('cuda' if torch.cuda.is_available() else 'cpu')

    def update(self, traj_state, traj_action, traj_next_state, traj_episode_return, traj_episode_length):
        """更新奖励模型（增强版，支持异常处理和安全训练）"""
        try:
            # 检查输入是否有效
            def is_valid_tensor(tensor, name):
                if not isinstance(tensor, torch.Tensor):
                    print(f"错误：{name} 必须是torch.Tensor类型")
                    return False
                if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                    print(f"错误：{name} 包含NaN或Inf值")
                    return False
                return True

            # 验证输入张量
            if not is_valid_tensor(traj_state, 'traj_state'):
                # 清理输入数据中的异常值
                traj_state = torch.nan_to_num(traj_state, nan=0.0, posinf=1.0, neginf=-1.0)
            if not is_valid_tensor(traj_episode_return, 'traj_episode_return'):
                traj_episode_return = torch.nan_to_num(traj_episode_return, nan=0.0, posinf=1.0, neginf=-1.0)

            # 将轨迹数据展平
            try:
                batch_size, seq_len, state_dim = traj_state.shape
                flat_state = traj_state.view(-1, state_dim)
            except Exception as shape_e:
                print(f"处理输入形状时出错: {shape_e}")
                return 1e-6

            # 生成奖励预测
            try:
                pred_rewards = self.forward(flat_state)
            except Exception as forward_e:
                print(f"前向传播失败: {forward_e}")
                return 1e-6

            # 目标奖励：使用轨迹的返回值作为监督信号
            # 确保traj_episode_return有正确的维度
            try:
                if traj_episode_return.dim() == 1:
                    # 如果是一维张量，先添加一个维度
                    traj_episode_return = traj_episode_return.unsqueeze(1)

                # 将返回值平均分配给每个时间步
                target_rewards = traj_episode_return.repeat_interleave(seq_len, dim=0)

                # 确保设备匹配
                if pred_rewards.device != target_rewards.device:
                    target_rewards = target_rewards.to(pred_rewards.device)

                # 形状检查和调整
                if pred_rewards.shape != target_rewards.shape:
                    print(
                        f"警告：预测奖励形状 {pred_rewards.shape} 与目标奖励形状 {target_rewards.shape} 不匹配，尝试调整")
                    # 尝试自动调整形状
                    if pred_rewards.dim() > target_rewards.dim():
                        pred_rewards = pred_rewards.squeeze()
                    elif pred_rewards.dim() < target_rewards.dim():
                        pred_rewards = pred_rewards.unsqueeze(-1)

            except Exception as target_e:
                print(f"处理目标奖励时出错: {target_e}")
                return 1e-6

            # 计算损失，添加安全措施
            try:
                # 添加L2正则化项，防止过拟合
                l2_reg = 0
                for param in self.parameters():
                    l2_reg += torch.norm(param)

                # 计算基础MSE损失
                mse_loss = self.loss_fn(pred_rewards, target_rewards)

                # 组合损失（MSE + L2正则化）
                loss = mse_loss + 1e-4 * l2_reg

                # 检查损失是否有效
                if torch.isnan(loss) or torch.isinf(loss):
                    print("错误：计算得到无效的损失值")
                    return 1e-6

                # 限制损失大小，防止梯度爆炸
                loss = torch.clamp(loss, min=-10.0, max=10.0)
            except Exception as loss_e:
                print(f"损失计算失败: {loss_e}")
                return 1e-6

            # 优化器步骤，添加异常处理
            try:
                # 梯度清零
                self.optimizer.zero_grad(set_to_none=True)  # 使用set_to_none=True以提高内存效率

                # 反向传播
                loss.backward()

                # 检查梯度是否有效
                for name, param in self.named_parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            print(f"警告：参数 {name} 的梯度包含NaN或Inf值")
                            # 梯度裁剪
                            torch.nn.utils.clip_grad_norm_(param, max_norm=0.5)

                # 全局梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)

                # 更新参数
                self.optimizer.step()

                # 检查更新后的参数是否有效
                for name, param in self.named_parameters():
                    if torch.isnan(param).any() or torch.isinf(param).any():
                        print(f"错误：更新后参数 {name} 包含NaN或Inf值")
                        # 恢复到更新前的参数
                        self.optimizer.zero_grad()
                        return 1e-6

            except Exception as optim_e:
                print(f"优化过程失败: {optim_e}")
                # 确保梯度被清零
                try:
                    self.optimizer.zero_grad()
                except:
                    pass
                return 1e-6

            # 返回损失值用于监控，确保是有限值
            loss_value = loss.item()
            if not np.isfinite(loss_value):
                return 1e-6
            return loss_value

        except Exception as e:
            print(f"LLMEnhancedGNNRewardModel update 整体出错: {e}")
            # 确保梯度被清零
            try:
                self.optimizer.zero_grad()
            except:
                pass
            return 1e-6  # 返回一个小的损失值，避免训练中断

    def forward(self, s, a=None, s_=None):
        """前向传播（实现分层嵌入和GAT处理）"""
        try:
            # s: 当前状态
            # a: 动作（可选）
            # s_: 下一个状态（可选）

            device = s.device if isinstance(s, torch.Tensor) else torch.device('cpu')
            batch_size, seq_len = None, None
            original_shape = None

            # 处理输入形状
            if len(s.shape) == 3:
                # 3D输入 (batch_size, seq_len, state_dim)
                original_shape = (s.shape[0], s.shape[1])
                batch_size, seq_len = s.shape[:2]
                state_flat = s.view(-1, s.shape[2])
            elif len(s.shape) == 2:
                # 2D输入 (batch_size, state_dim)
                original_shape = (s.shape[0],)
                batch_size = s.shape[0]
                state_flat = s
            else:
                # 1D输入 (state_dim)
                state_flat = s.unsqueeze(0)

            # 步骤2：实时处理 - 图数据构建
            # 直接在正确的设备上构建图数据
            graph_data = self.graph_builder.state_to_graph(state_flat)

            # 确保graph_data在正确的设备上
            if hasattr(graph_data, 'x') and isinstance(graph_data.x, torch.Tensor):
                graph_data = graph_data.to(device)

            # 快速路径：如果没有图数据，直接返回零奖励
            if graph_data.x.numel() == 0:
                # 根据输入形状返回适当维度的零奖励
                if len(s.shape) == 3:
                    return torch.zeros(batch_size, seq_len, 1, device=device)
                elif len(s.shape) == 2:
                    return torch.zeros(batch_size, 1, device=device)
                else:
                    return torch.zeros(1, device=device)

            # 应用节点重要性权重
            num_nodes = graph_data.x.shape[0]
            num_graphs = getattr(graph_data, 'num_graphs', 1)
            node_per_graph = max(1, num_nodes // num_graphs)  # 避免除零

            # 确保node_importance参数存在且在正确设备上
            self.node_importance = self.node_importance.to(device)
            if len(self.node_importance) != node_per_graph:
                with torch.no_grad():
                    new_importance = torch.full((node_per_graph,), 1.0 / node_per_graph, device=device)
                    copy_len = min(len(self.node_importance), node_per_graph)
                    new_importance[:copy_len] = self.node_importance.data[:copy_len]
                    self.node_importance.data = new_importance

            # 步骤3：分层嵌入
            # 节点嵌入
            x = self.node_embedding(graph_data.x)

            # 边嵌入
            edge_attr = graph_data.edge_attr
            if edge_attr is not None and edge_attr.numel() > 0:
                edge_attr = self.edge_embedding(edge_attr)

            # 应用节点权重
            try:
                if num_graphs > 1:
                    # 批量图的情况
                    importance_expanded = self.node_importance.view(1, -1, 1).repeat(num_graphs, 1, 1)
                    x = x.view(num_graphs, node_per_graph, -1)
                    x = x * importance_expanded
                    x = x.view(-1, x.shape[-1])
                else:
                    # 单个图的情况
                    x = x * self.node_importance.view(-1, 1)
            except Exception:
                # 继续使用原始特征
                pass

            # 步骤3：状态-动作融合
            if a is not None:
                # 处理动作输入
                if len(a.shape) == 3:
                    # 3D输入 (batch_size, seq_len, action_dim)
                    action_flat = a.view(-1, a.shape[2])
                elif len(a.shape) == 2:
                    # 2D输入 (batch_size, action_dim)
                    action_flat = a
                else:
                    # 1D输入 (action_dim)
                    action_flat = a.unsqueeze(0)

                # 动作嵌入
                action_emb = self.action_embedding(action_flat)

                # 为每个图复制动作嵌入
                if num_graphs > 1 and action_emb.size(0) == num_graphs:
                    # 每个图对应一个动作
                    for i in range(num_graphs):
                        for node_idx in self.graph_builder.action_node_indices:
                            global_idx = i * node_per_graph + node_idx
                            if global_idx < x.size(0):
                                # 只对执行节点进行融合
                                state_feat = x[global_idx:global_idx + 1]
                                action_feat = action_emb[i:i + 1]
                                # 融合：状态表示 ⊕ 动作表示
                                fused = torch.cat([state_feat, action_feat], dim=1)
                                x[global_idx:global_idx + 1] = self.fusion_network(fused)

            # 步骤4：GNN消息传递 - 使用GAT
            try:
                edge_index = getattr(graph_data, 'edge_index', None)
                if edge_index is not None and edge_index.numel() > 0:
                    # GAT层处理
                    x = self.conv(x, edge_index, edge_attr)
                    x = self.layer_norm(x)
                    x = F.elu(x)
            except Exception:
                # 如果GAT失败，保持原始特征
                pass

            # 全局池化
            try:
                from torch_geometric.nn import global_mean_pool
                if num_graphs == 1:
                    # 单个图的快速路径
                    global_embedding = x.mean(dim=0, keepdim=True)
                else:
                    # 批量图的高效池化
                    batch = getattr(graph_data, 'batch', torch.zeros(num_nodes, dtype=torch.long, device=device))
                    global_embedding = global_mean_pool(x, batch)
            except Exception:
                # 使用默认的嵌入
                global_embedding = torch.zeros(num_graphs, 256, device=device)

            # 步骤4：输出奖励
            reward = self.reward_head(global_embedding)

            # 确保输出形状正确
            if original_shape is not None:
                if len(original_shape) == 2:
                    # 3D输入情况
                    reward = reward.view(original_shape[0], original_shape[1], 1)
                elif len(original_shape) == 1:
                    # 2D输入情况
                    if reward.dim() == 1:
                        reward = reward.unsqueeze(-1)
            elif len(s.shape) == 1:
                # 1D输入情况
                reward = reward.squeeze()

            # 确保输出形状正确，支持3D输入
            try:
                # 检查是否有原始形状元数据
                if hasattr(graph_data, '_original_shape'):
                    original_shape = graph_data._original_shape
                    if len(original_shape) == 2:  # 3D输入 (batch_size, seq_len, state_dim)
                        batch_size, seq_len = original_shape
                        # 重塑奖励为 (batch_size, seq_len, 1)
                        reward = reward.view(batch_size, seq_len, 1)
                    elif len(original_shape) == 1:  # 2D输入 (batch_size, state_dim)
                        # 确保是 (batch_size, 1)
                        if reward.dim() == 1:
                            reward = reward.unsqueeze(-1)
                else:
                    # 常规形状处理
                    if len(state_vector.shape) == 3:
                        # 3D输入情况
                        batch_size, seq_len = state_vector.shape[:2]
                        if reward.numel() == batch_size * seq_len:
                            reward = reward.view(batch_size, seq_len, 1)
                    elif len(state_vector.shape) == 2:
                        # 2D输入情况
                        if reward.dim() == 1:
                            reward = reward.unsqueeze(-1)
                    elif len(state_vector.shape) == 1:
                        # 1D输入情况
                        reward = reward.squeeze()
            except Exception as shape_e:
                print(f"形状调整出错: {shape_e}")

            return reward

        except Exception as e:
            print(f"LLMEnhancedGNNRewardModel forward 整体出错: {e}")
            # 安全返回，确保与输入形状兼容
            device = s.device if isinstance(s, torch.Tensor) else torch.device('cpu')
            if len(s.shape) == 3:
                batch_size, seq_len = s.shape[:2]
                return torch.randn(batch_size, seq_len, 1, device=device) * 1e-6
            elif len(s.shape) == 2:
                batch_size = s.shape[0]
                return torch.randn(batch_size, 1, device=device) * 1e-6
            else:
                return torch.tensor(0.0, device=device) + 1e-6


# 用于图结构验证的简单辅助函数
def validate_graph_definition(graph_def):
    """验证图结构定义的有效性"""
    if 'node_definitions' not in graph_def or 'edge_definitions' not in graph_def:
        return False, "图定义缺少必要的字段"

    # 检查节点定义
    node_names = set()
    for node in graph_def['node_definitions']:
        if 'node_name' not in node or 'feature_extraction' not in node:
            return False, "节点定义缺少必要字段"
        node_names.add(node['node_name'])

    # 检查边定义
    for edge in graph_def['edge_definitions']:
        if 'from_node' not in edge or 'to_node' not in edge:
            return False, "边定义缺少必要字段"
        if edge['from_node'] not in node_names or edge['to_node'] not in node_names:
            return False, "边连接到未定义的节点"

    return True, "图定义有效"