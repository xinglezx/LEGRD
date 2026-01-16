import os
import sys
import json
import torch
import numpy as np
from reward_model.chat_with_deepseek import callgpt_for_graph
from reward_model.prompt_template import Task_descriptions
import argparse

# 设置中文显示
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 确保中文正常显示
def ensure_chinese_display():
    import matplotlib.font_manager as fm
    # 检查是否有中文字体
    font_list = fm.findSystemFonts(fontpaths=None, fontext='ttf')
    chinese_fonts = [f for f in font_list if any(chinese in os.path.basename(f).lower() for chinese in ['simhei', 'heiti', 'microsoftyahei', 'msyh', 'wenquanyi'])]
    if not chinese_fonts:
        print("警告: 未找到中文字体，图表中的中文可能无法正常显示")

# 生成图结构定义
def generate_graph_definition(env_name, output_dir='graph_definitions'):
    """使用LLM生成环境的图结构定义"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 检查是否已有图定义
    graph_path = os.path.join(output_dir, f'{env_name}_graph.json')
    if os.path.exists(graph_path):
        print(f"环境 {env_name} 的图结构定义已存在，加载已有的图定义...")
        with open(graph_path, 'r') as f:
            return json.load(f)
    
    # 获取任务描述
    if env_name in Task_descriptions:
        task_description = Task_descriptions[env_name]
    else:
        task_description = f"{env_name}环境的默认任务描述"
    
    print(f"开始使用LLM生成环境 {env_name} 的图结构定义...")
    print(f"任务描述: {task_description}")
    
    # 使用LLM生成图结构
    graph_definition = callgpt_for_graph(env_name, save_dir=output_dir)
    
    # 保存图结构定义
    with open(graph_path, 'w', encoding='utf-8') as f:
        json.dump(graph_definition, f, ensure_ascii=False, indent=2)
    
    print(f"图结构定义已保存到 {graph_path}")
    
    # 可视化图结构
    visualize_graph_structure(graph_definition, env_name, output_dir)
    
    return graph_definition

# 可视化图结构
def visualize_graph_structure(graph_definition, env_name, output_dir):
    """可视化图结构定义"""
    try:
        import networkx as nx
        import matplotlib.pyplot as plt
        
        G = nx.DiGraph()
        
        # 添加节点
        node_labels = {}
        for node in graph_definition['node_definitions']:
            node_name = node['node_name']
            G.add_node(node_name)
            node_labels[node_name] = node_name
        
        # 添加边
        edge_labels = {}
        for edge in graph_definition['edge_definitions']:
            from_node = edge['from_node']
            to_node = edge['to_node']
            edge_type = edge.get('edge_type', 'connection')
            G.add_edge(from_node, to_node, label=edge_type)
            edge_labels[(from_node, to_node)] = edge_type
        
        # 绘制图
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(G, k=1.0, iterations=50)
        
        # 绘制节点
        node_sizes = []
        for node in G.nodes():
            # 找到节点定义
            node_def = next((n for n in graph_definition['node_definitions'] if n['node_name'] == node), None)
            if node_def and node_def.get('importance') == 'high':
                node_sizes.append(800)
            elif node_def and node_def.get('importance') == 'medium':
                node_sizes.append(600)
            else:
                node_sizes.append(400)
        
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='#7f7fff', alpha=0.8)
        nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=12)
        nx.draw_networkx_edges(G, pos, width=1.0, alpha=0.8, edge_color='#888888')
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=10)
        
        plt.title(f'{env_name} 环境的图结构', fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        
        # 保存图像
        image_path = os.path.join(output_dir, f'{env_name}_graph_visualization.png')
        plt.savefig(image_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"图结构可视化已保存到 {image_path}")
    except ImportError:
        print("警告: 无法导入networkx或matplotlib，跳过图结构可视化")
    except Exception as e:
        print(f"警告: 图结构可视化失败: {e}")

# 训练带GNN奖励模型的算法
def train_with_gnn_reward_model(env_name, graph_definition_path, policy_type='PPO', args=None):
    """训练带GNN奖励模型的算法"""
    # 调用相应的主函数进行训练
    print(f"开始训练带GNN奖励模型的{policy_type}策略...")
    
    # 构建目标脚本能识别的参数列表
    # 排除llm_gnn_main.py特有的参数，只保留目标脚本可能需要的参数
    target_args = []
    # 添加基本参数
    target_args.extend(['--env', env_name])
    target_args.extend(['--rd_method', 'LLM_GNN'])
    target_args.extend(['--graph_definition_path', graph_definition_path])
    
    # 根据不同算法添加策略类型参数
    if policy_type != 'PPO':
        target_args.extend(['--policy', policy_type])
    
    # 根据不同算法添加特定参数
    if policy_type == 'PPO':
        target_args.extend(['--state_norm'])
        target_args.extend(['--reward_scale'])
    
    # 添加额外参数
    if args:
        for key, value in args.items():
            # 避免重复添加已经处理过的基本参数
            if key not in ['env', 'rd_method', 'graph_definition_path', 'policy']:
                target_args.extend([f"--{key}", str(value)])
    
    if policy_type == 'PPO':
        # 由于ppo_main.py没有定义main函数，而是直接在__main__块中执行代码
        # 我们使用subprocess启动新进程来执行它，确保命令行参数正确传递
        import subprocess
        subprocess.run([sys.executable, '-m', 'ppo_main'] + target_args)
    else:
        # 对于其他算法（TD3、DDPG、SAC等），使用main.py
        # 由于main.py也没有定义main函数，直接在__main__块中执行代码
        # 我们使用subprocess启动新进程来执行它，确保命令行参数正确传递
        import subprocess
        subprocess.run([sys.executable, '-m', 'main'] + target_args)

# 兼容旧版接口
def train_ppo_with_gnn_reward_model(env_name, graph_definition_path, args=None):
    """训练带GNN奖励模型的PPO（兼容旧版接口）"""
    train_with_gnn_reward_model(env_name, graph_definition_path, policy_type='PPO', args=args)

# 主函数
def main():
    """使用LLM生成环境图结构并训练GNN奖励模型的主函数"""
    parser = argparse.ArgumentParser(description='使用LLM生成环境图结构并训练GNN奖励模型')
    parser.add_argument('--env', type=str, default='HalfCheetah-v4', help='环境名称')
    parser.add_argument('--skip_graph_generation', action='store_true', help='跳过图结构生成，直接使用已有的图结构')
    parser.add_argument('--graph_dir', type=str, default='graph_definitions', help='图结构定义存储目录')
    parser.add_argument('--train', action='store_true', help='是否训练模型')
    parser.add_argument('--policy', type=str, default='PPO', choices=['PPO', 'TD3', 'DDPG', 'SAC'], help='选择强化学习算法')
    
    args = parser.parse_args()
    
    # 确保中文正常显示
    ensure_chinese_display()
    
    # 生成或加载图结构定义
    if not args.skip_graph_generation:
        graph_definition = generate_graph_definition(args.env, args.graph_dir)
    
    graph_path = os.path.join(args.graph_dir, f'{args.env}_graph.json')
    
    # 打印图结构摘要
    if os.path.exists(graph_path):
        with open(graph_path, 'r') as f:
            graph_def = json.load(f)
        print(f"\n图结构摘要:")
        print(f"节点数量: {len(graph_def.get('node_definitions', []))}")
        print(f"边数量: {len(graph_def.get('edge_definitions', []))}")
        print("节点列表:")
        for node in graph_def.get('node_definitions', []):
            print(f"  - {node['node_name']}: {node['description']}")
    
    # 训练模型
    if args.train:
        # 准备额外的参数
        extra_args = {
            'rd_method': 'LLM_GNN',
            'graph_definition_path': graph_path
        }
        
        # 调用通用训练函数，传入选择的算法类型
        train_with_gnn_reward_model(args.env, graph_path, policy_type=args.policy, args=extra_args)
    
    print("\n流程完成！")

if __name__ == '__main__':
    main()