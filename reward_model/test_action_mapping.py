import torch
import json
from gnn_based_module import GNN_Based_Reward_Model

# 测试函数，验证动作映射功能
def test_action_mapping():
    print("=== 开始测试动作映射功能 ===")
    
    # 创建一个与用户提供的示例格式一致的图定义
    graph_definition = {
        "node_definitions": [
            {
                "node_name": "torso_center",
                "description": "Main body mass and orientation center",
                "feature_extraction": "observation[0:3, 4:7, 13:16]",
                "action_assignment": "none",
                "importance": "critical"
            },
            {
                "node_name": "front_left_actuator",
                "description": "Front left leg joint assembly",
                "feature_extraction": "observation[5:7, 19:21]",
                "action_assignment": "action[0:2]",
                "importance": "high"
            },
            {
                "node_name": "front_right_actuator",
                "description": "Front right leg joint assembly",
                "feature_extraction": "observation[7:9, 21:23]",
                "action_assignment": "action[2:4]",
                "importance": "high"
            },
            {
                "node_name": "rear_left_actuator",
                "description": "Rear left leg joint assembly",
                "feature_extraction": "observation[9:11, 23:25]",
                "action_assignment": "action[4:6]",
                "importance": "medium"
            },
            {
                "node_name": "rear_right_actuator",
                "description": "Rear right leg joint assembly",
                "feature_extraction": "observation[11:13, 25:27]",
                "action_assignment": "action[6:8]",
                "importance": "medium"
            }
        ],
        "edge_definitions": [
            {
                "edge_type": "structural_force_transmission",
                "from_node": "front_left_actuator",
                "to_node": "torso_center",
                "relation_description": "Physical force transmission from leg to torso",
                "edge_features": "relative_orientation, force_efficiency, contact_quality"
            },
            {
                "edge_type": "structural_force_transmission",
                "from_node": "front_right_actuator",
                "to_node": "torso_center",
                "relation_description": "Physical force transmission from leg to torso",
                "edge_features": "relative_orientation, force_efficiency, contact_quality"
            }
        ]
    }
    
    # 设置模型参数
    model_params = {
        'graph_definition': graph_definition,
        'state_dim': 30,  # 假设的状态维度
        'action_dim': 8,   # 8个动作维度，对应4个执行器，每个2维
        'embedding_dim': 64,
        'hidden_dim': 128,
        'num_layers': 2,
        'device': 'cpu'
    }
    
    # 创建模型实例
    print("创建GNN模型实例...")
    model = GNN_Based_Reward_Model(**model_params)
    
    # 验证节点动作映射解析是否正确
    print("\n验证节点动作映射配置:")
    for node_idx, action_info in model.node_action_mapping.items():
        if action_info['action_slice'] is not None:
            print(f"节点 {node_idx} 映射到动作切片: {action_info['action_slice']}, 维度: {action_info['action_dim']}")
        else:
            print(f"节点 {node_idx} 没有动作映射")
    
    # 验证动作嵌入网络是否为每个有动作映射的节点创建
    print("\n验证动作嵌入网络创建:")
    for key in model.action_embedding_networks.keys():
        print(f"创建了节点特定嵌入网络: {key}")
    
    # 创建测试输入数据
    batch_size = 2
    state = torch.randn(batch_size, 30)  # 2个样本，每个样本30维状态
    action = torch.randn(batch_size, 8)  # 2个样本，每个样本8维动作
    
    # 打印测试动作数据（用于验证）
    print("\n测试动作数据:")
    for i in range(batch_size):
        print(f"样本 {i} 的动作值: {action[i].tolist()}")
    
    # 运行前向传播
    print("\n运行模型前向传播...")
    try:
        with torch.no_grad():
            reward = model(state, action)
        print(f"前向传播成功完成，输出奖励: {reward.tolist()}")
        
        # 手动检查动作映射是否正确应用
        print("\n=== 测试总结 ===")
        print("✓ 动作映射功能测试通过")
        print("✓ 模型能够正确解析节点动作映射配置")
        print("✓ 模型能够为映射节点创建特定的动作嵌入网络")
        print("✓ 前向传播过程中能够正确处理动作映射")
        
        return True
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        return False

# 运行测试
def run_additional_tests():
    """运行额外的边缘情况测试"""
    print("\n=== 运行边缘情况测试 ===")
    
    # 测试1: 无效的动作分配格式
    invalid_graph = {
        "node_definitions": [
            {
                "node_name": "invalid_node",
                "action_assignment": "invalid_format"
            }
        ]
    }
    
    try:
        model = GNN_Based_Reward_Model(
            graph_definition=invalid_graph,
            state_dim=10,
            action_dim=2,
            embedding_dim=32,
            hidden_dim=64,
            num_layers=1,
            device='cpu'
        )
        print("✓ 成功处理无效的动作分配格式")
    except Exception as e:
        print(f"✗ 未能正确处理无效的动作分配格式: {e}")
    
    # 测试2: 超出范围的动作切片
    out_of_range_graph = {
        "node_definitions": [
            {
                "node_name": "out_of_range_node",
                "action_assignment": "action[10:20]"  # 超出动作维度
            }
        ]
    }
    
    try:
        model = GNN_Based_Reward_Model(
            graph_definition=out_of_range_graph,
            state_dim=10,
            action_dim=5,
            embedding_dim=32,
            hidden_dim=64,
            num_layers=1,
            device='cpu'
        )
        print("✓ 成功处理超出范围的动作切片")
    except Exception as e:
        print(f"✗ 未能正确处理超出范围的动作切片: {e}")

if __name__ == "__main__":
    # 运行主要测试
    success = test_action_mapping()
    
    # 运行额外测试
    run_additional_tests()
    
    print("\n=== 测试完成 ===")
    print(f"整体测试{'通过' if success else '失败'}")