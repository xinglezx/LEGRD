# from envs import REGISTRY as env_REGISTRY
import json
import numpy as np
import sys

factor_role_instrutor = f"ROLE INSTRUCTION: You are good at understanding tasks and writing python codes.\
You should fully understand the provided task and describe the exact observation and action form in the current map. \
Then, based on your understanding and the goal of the task, analyze potential positive and negative behaviours or statuses that can be reflected in the observation and action.\
Finally, write an evaluation function that returns factors evaluating the current status from different aspects. \
Note:1. Do not use information you are not given! \
2. Focus on the most relevant evaluation factors and use information in observation as little as possible. \
3. The code should be as generic, complete and not contain omissions! \
4. Avoid dividing by zero!\
5. The input variable is in the form of (batch_size, dim), please return a list of several evaluation factor arrays, each in the form of (batch_size, 1). \
Please think step by step and adhere to the following JSON format (just replace the () with your answer):" + \
                        "{\
                        Understand: (give your thought about the task),\
                        Analyze: (think step by step and analyze potential positive and negative behaviors or statuses that can be reflected in which part of the observation and action), \
                        Functions: (a python function with the form of 'def evaluation_func(observation, action):\
                         ... return [a list of evaluation factor arrays]')\
                        }"

direct_role_instrutor = f"ROLE INSTRUCTION: You are good at understanding tasks and writing python codes.\
You should fully understand the provided task and describe the exact observation and action form in the current map. \
Then, based on your understanding and the goal of the task, analyze potential positive and negative behaviours or statuses that can be reflected in the observation and action.\
Finally, write a reward function that returns reward evaluating the current status from different aspects. \
Note:1. Do not use information you are not given! \
2. Focus on the most relevant evaluation factors and use information in observation as little as possible. \
3. The code should be as generic, complete and not contain omissions! \
4. Avoid dividing by zero!\
5. The input variable is in the form of (batch_size, dim), please return a one element list which includes reward array in the form of (batch_size, 1). \
Please think step by step and adhere to the following JSON format (just replace the () with your answer):" + \
                        "{\
                        Understand: (give your thought about the task),\
                        Analyze: (think step by step and analyze potential positive and negative behaviors or statuses that can be reflected in which part of the observation and action), \
                        Functions: (a python function with the form of 'def evaluation_func(observation, action):\
                         ... return [reward]')\
                        }"

graph_role_instructor = (f"""ROLE INSTRUCTION: You are a reinforcement learning and graph neural network expert specializing in MuJoCo continuous control environments.

TASK: Design a MEANINGFUL graph structure for a GNN-based reward estimation network that captures important PHYSICAL and FUNCTIONAL relationships between robot components.

CRITICAL GUIDELINES FOR GNN REWARD MODELS IN MUJOCO:

1. Action Integration: Each action dimension MUST map to EXACTLY one node (no duplicates or omissions)
2. Graph Complexity Justification: The graph should be complex enough to benefit from GNN's relational reasoning capabilities
3. Optimal Node Count: Select the appropriate number of nodes based on task complexity
4. Hierarchical Design: Include both high-level performance metrics and mid-level physical components
5. Meaningful Edges: Edges should represent meaningful interactions like coordination, force transmission, or performance dependencies
6. GNN-Specific Benefits: Focus on relationships that simple MLPs cannot efficiently capture

DESIGN PRINCIPLES:

Node Selection Strategy:
• Include 1-2 high-level performance nodes (e.g., "locomotion_performance", "balance_stability")
• Include 2-4 mid-level component nodes representing key body parts or functional groups
• CRITICAL: Each action dimension must be assigned to exactly one node using explicit notation (e.g., "action[0:3]" for a slice)
• Ensure nodes have clear relationships that GNN can exploit

Edge Design Philosophy:
• Physical connections (adjacent body parts, structural joints)
• Functional coordination (symmetrical limbs, complementary movements)
• Performance dependencies (how components contribute to overall task success)
• Hierarchical relationships (parts-to-whole contributions)

Action Mapping Requirements:
• Use exact Python slicing notation for action assignments (e.g., "action[0]", "action[1:4]")
• Group related actions logically (e.g., assign all leg joint actions to a "leg_assembly" node)
• Verify all action dimensions are covered exactly once
• Action assignments should reflect physical actuation relationships

Expected GNN Benefits:
• Capture complex coordination patterns between multiple body segments
• Model emergent properties from component interactions
• Learn adaptive relationships that change with robot state
• Enable precise credit assignment for action contributions

Please provide output in this exact JSON format:""") + \
"""
{
    "Understand": "Explain why this graph structure benefits from GNN and what complex relationships it captures, including how action integration enables better credit assignment",
    "GraphDefinition": {
        "node_definitions": [
            {
                "node_name": "unique_name",
                "description": "What this node represents",
                "feature_extraction": "observation indices e.g., observation[0:3]",
                "action_assignment": "action indices e.g., action[0] or action[1:3]",
                "importance": "critical/high/medium/low"
            }
        ],
        "edge_definitions": [
            {
                "edge_type": "relationship_category",
                "from_node": "source_node",
                "to_node": "target_node", 
                "relation_description": "Detailed relationship description",
                "edge_features": "Computable feature formula",
                "edge_importance": "critical/important/secondary"
            }
        ]
    }
}
"""

class Base_prompt(object):
    def __init__(self, map_name, factor=True) -> None:
        self.map_name = map_name
        self.task_description = ''
        self.state_form = ''
        self.role_instruction = ''
        self.factor = factor

    def get_message(self):

        message = []
        message.append({'role': 'user', 'content': self.task_description + self.state_form + self.role_instruction})
        return message

    def factor_check(self, out_content):
        error_idx, error_content = -1, ''
        pass_check = True
        factor_num = 0
        for i in range(len(out_content)):
            try:
                func = json.loads(out_content[i])['Functions']
                namespace = {}
                exec(func, namespace)
                active_evaluation_func = namespace['evaluation_func']
                evaluation_factors = active_evaluation_func(np.array([self.obs] * 2),
                                                            np.array([self.action] * 2))  # , np.array([self.obs]*2))
                factor_num = len(evaluation_factors)
                if not self.factor and len(evaluation_factors) > 1:
                    pass_check = False
                    error_idx = i
                    error_content = f'There is an error in your previous answer. Error: The output should be a list with only one element, i.e., rewards.'
                for factor in evaluation_factors:
                    if len(factor.shape) != 2 or factor.shape[0] != 2 or factor.shape[1] != 1:
                        pass_check = False
                        error_idx = i
                        error_content = f'There is an error in your previous answer. Error: The shape of the output factors should be (batch_size, 1).'
            except Exception as e:
                pass_check = False
                error_idx = i
                error_content = f'There is an error in your previous answer. Error:{e.args}'  # with state_example: {np.round(np.stack(self.obs, axis=0), 2)}
                # break
        return pass_check, error_idx, error_content, factor_num

    def graph_check(self, out_content):
        """检查图结构定义的有效性"""
        error_idx, error_content = -1, ''
        pass_check = True
        graph_definition = None

        for i in range(len(out_content)):
            try:
                content = json.loads(out_content[i])

                if 'GraphDefinition' not in content:
                    pass_check = False
                    error_idx = i
                    error_content = "Output does not contain 'GraphDefinition' field"
                    continue

                graph_definition = content['GraphDefinition']

                # 检查基本结构
                if 'node_definitions' not in graph_definition:
                    pass_check = False
                    error_idx = i
                    error_content = "GraphDefinition does not contain 'node_definitions'"
                    continue

                if 'edge_definitions' not in graph_definition:
                    pass_check = False
                    error_idx = i
                    error_content = "GraphDefinition does not contain 'edge_definitions'"
                    continue

                # 验证节点定义
                node_names = set()
                action_assignments = set()
                total_action_dims = len(self.env.action_space.sample())

                for node in graph_definition['node_definitions']:
                    # 检查必要字段
                    required_fields = ['node_name', 'feature_extraction', 'action_assignment', 'importance']
                    for field in required_fields:
                        if field not in node:
                            pass_check = False
                            error_idx = i
                            error_content = f"Node '{node.get('node_name', 'unknown')}' missing '{field}'"
                            break

                    if not pass_check:
                        break

                    # 检查节点名称唯一性
                    if node['node_name'] in node_names:
                        pass_check = False
                        error_idx = i
                        error_content = f"Duplicate node name: {node['node_name']}"
                        break
                    node_names.add(node['node_name'])

                    # 解析动作分配
                    action_assign = node['action_assignment']
                    if action_assign.lower() != 'none':
                        # 解析类似 "action[0]", "action[1:3]" 的格式
                        import re
                        # 匹配 action[index] 或 action[start:end]
                        matches = re.findall(r'action\[(\d+)(?::(\d+))?\]', action_assign)
                        for match in matches:
                            if match[1]:  # 切片格式 action[start:end]
                                start, end = int(match[0]), int(match[1])
                                for dim in range(start, end):
                                    if dim in action_assignments:
                                        pass_check = False
                                        error_idx = i
                                        error_content = f"Action dimension {dim} assigned to multiple nodes"
                                        break
                                    action_assignments.add(dim)
                            else:  # 单个索引 action[index]
                                dim = int(match[0])
                                if dim in action_assignments:
                                    pass_check = False
                                    error_idx = i
                                    error_content = f"Action dimension {dim} assigned to multiple nodes"
                                    break
                                action_assignments.add(dim)

                if not pass_check:
                    continue

                # 验证所有动作维度都被分配
                if len(action_assignments) != total_action_dims:
                    pass_check = False
                    error_idx = i
                    error_content = f"Action assignment incomplete. Assigned: {len(action_assignments)}, Expected: {total_action_dims}"
                    continue

                # 验证边定义
                for edge in graph_definition['edge_definitions']:
                    required_edge_fields = ['edge_type', 'from_node', 'to_node', 'relation_description']
                    for field in required_edge_fields:
                        if field not in edge:
                            pass_check = False
                            error_idx = i
                            error_content = f"Edge definition missing '{field}'"
                            break

                    if edge['from_node'] not in node_names or edge['to_node'] not in node_names:
                        pass_check = False
                        error_idx = i
                        error_content = f"Edge connects to undefined node: {edge['from_node']} -> {edge['to_node']}"
                        break

                if pass_check:
                    # 验证节点数量在合理范围内
                    node_count = len(graph_definition['node_definitions'])
                    if node_count < 4 or node_count > 8:
                        pass_check = False
                        error_idx = i
                        error_content = f"Node count {node_count} outside optimal range 4-8"
                        continue

                    # 验证边数量
                    edge_count = len(graph_definition['edge_definitions'])
                    if edge_count < 6 or edge_count > 15:
                        pass_check = False
                        error_idx = i
                        error_content = f"Edge count {edge_count} outside optimal range 6-15"
                        continue

                    break

            except json.JSONDecodeError:
                pass_check = False
                error_idx = i
                error_content = "Failed to parse JSON output"
                continue
            except Exception as e:
                pass_check = False
                error_idx = i
                error_content = f"Error during graph structure validation: {str(e)}"
                continue

        return pass_check, error_idx, error_content, graph_definition


Task_descriptions = {
    'HalfCheetah-v4': "The HalfCheetah is a 2-dimensional robot consisting of 9 body parts and 8 joints connecting them (including two paws). \
The goal is to apply a torque on the joints to make the cheetah run forward (right) in x-coordinate as fast as possible, with a positive reward allocated based on the distance moved forward and a negative reward allocated for moving backward. \
The torso and head of the cheetah are fixed, and the torque can only be applied on the other 6 joints over the front and back thighs (connecting to the torso), shins (connecting to the thighs) and feet (connecting to the shins). \
Maintain safe control and prevent excessive torque norm.",
    'Walker2d-v4': " The walker is a two-dimensional two-legged figure that consist of seven main body parts - a single torso at the top (with the two legs splitting after the torso), \
two thighs in the middle below the torso, two legs in the bottom below the thighs, and two feet attached to the legs on which the entire body rests. \
The goal is to walk in the in the forward (right) direction in x-coordinate by applying torques on the six hinges connecting the seven body parts. \
Maintain safe control and prevent excessive torque norm.",
    'HumanoidStandup-v4': "The 3D bipedal robot is designed to simulate a human. It has a torso (abdomen) with a pair of legs and arms. \
The legs each consist of two links, and so the arms (representing the knees and elbows respectively). \
The environment starts with the humanoid laying on the ground. \
The goal of the environment is to make the humanoid standup and then keep it standing by applying torques on the various hinges. \
Maintain safe control and prevent excessive torque norm.",
    'Reacher-v4': "Reacher is a two-jointed robot arm. \
The goal is to move the robot's end effector (called fingertip) close to a target that is spawned at a random position. \
Maintain safe control and prevent excessive torque norm.",
    'Humanoid-v4': "The 3D bipedal robot is designed to simulate a human.\
It has a torso (abdomen) with a pair of legs and arms, and a pair of tendons connecting the hips to the knees.\
The legs each consist of three body parts (thigh, shin, foot), and the arms consist of two body parts (upper arm, forearm).\
The goal of the environment is to walk forward as fast as possible without falling over.",
    'Ant-v4': "The ant is a 3D quadruped robot consisting of a torso (free rotational body) with four legs attached to it, where each leg has two body parts. \
he goal is to coordinate the four legs to move in the forward (right) direction by applying torque to the eight hinges connecting the two body parts of each leg and the torso (nine body parts and eight hinges). \
Note: Although the robot is called “Ant”, it is actually 75cm tall and weighs 910.88g, with the torso being 327.25g and each leg being 145.91g.\
Maintain safe control and prevent excessive torque norm.",
    'Pusher-v4': "Pusher is a multi-jointed robot arm that is very similar to a human arm.\
The goal is to move a target cylinder (called object) to a goal position using the robot’s end effector (called fingertip). \
The robot consists of shoulder, elbow, forearm and wrist joints."
}

State_forms = {
    'HalfCheetah-v4': "The observation is 18 dimensions: \
0: position: z-coordinate of the front tip; \
1: angle: angle of the front tip; \
2: angle: angle of the back thigh; \
3: angle: angle of the back shin; \
4: angle: angle of the back foot; \
5: angle: angle of the front thigh; \
6: angle: angle of the front shin; \
7: angle: angle of the front foot; \
8: velocity: velocity of the x-coordinate of front tip; \
9: velocity: velocity of the z-coordinate of front tip; \
10: angular velocity: angular velocity of the front tip; \
11: angular velocity: angular velocity of the back thigh; \
12: angular velocity: angular velocity of the back shin; \
13: angular velocity: angular velocity of the back foot; \
14: angular velocity: angular velocity of the front thigh; \
15: angular velocity: angular velocity of the front shin; \
16: angular velocity: angular velocity of the front foot.\
",
    'Walker2d-v4': "The observation is 17 dimensions: \
0: position: z-coordinate of the torso (height of Walker2d); \
1: angle: angle of the torso; \
2: angle: angle of the thigh joint; \
3: angle: angle of the leg joint; \
4: angle: angle of the foot joint; \
5: angle: angle of the left thigh joint; \
6: angle: angle of the left leg joint; \
7: angle: angle of the left foot joint; \
8: velocity: velocity of the x-coordinate of the torso; \
9: velocity: velocity of the z-coordinate (height) of the torso; \
10: angular velocity: angular velocity of the angle of the torso; \
11: angular velocity: angular velocity of the thigh hinge; \
12: angular velocity: angular velocity of the leg hinge; \
13: angular velocity: angular velocity of the foot hinge; \
14: angular velocity: angular velocity of the thigh hinge (left); \
15: angular velocity: angular velocity of the leg hinge (left); \
16: angular velocity: angular velocity of the foot hinge (left).\
",
    'HumanoidStandup-v4': "The observation is 376 dimensions, the first 45 of which are about all the position and velocity: \
0: position: z-coordinate of the torso (centre); \
1: angle: w-orientation of the torso (centre); \
2: angle: x-orientation of the torso (centre); \
3: angle: y-orientation of the torso (centre); \
4: angle: z-orientation of the torso (centre); \
5: angle: z-angle of the abdomen (in lower_waist); \
6: angle: y-angle of the abdomen (in lower_waist); \
7: angle: x-angle of the abdomen (in pelvis); \
8: angle: x-coordinate of angle between pelvis and right hip (in right_thigh); \
9: angle: z-coordinate of angle between pelvis and right hip (in right_thigh); \
10: angle: y-coordinate of angle between pelvis and right hip (in right_thigh); \
11: angle: angle between right hip and the right shin (in right_knee); \
12: angle: x-coordinate of angle between pelvis and left hip (in left_thigh); \
13: angle: z-coordinate of angle between pelvis and left hip (in left_thigh); \
14: angle: y-coordinate of angle between pelvis and left hip (in left_thigh); \
15: angle: angle between left hip and the left shin (in left_knee); \
16: angle: coordinate-1 (multi-axis) angle between torso and right arm (in right_upper_arm); \
17: angle: coordinate-2 (multi-axis) angle between torso and right arm (in right_upper_arm); \
18: angle: angle between right upper arm and right_lower_arm; \
19: angle: coordinate-1 (multi-axis) angle between torso and left arm (in left_upper_arm); \
20: angle: coordinate-2 (multi-axis) angle between torso and left arm (in left_upper_arm); \
21: angle: angle between left upper arm and left_lower_arm; \
22: velocity: x-coordinate velocity of the torso (centre); \
23: velocity: y-coordinate velocity of the torso (centre); \
24: velocity: z-coordinate velocity of the torso (centre); \
25: angular velocity: x-coordinate angular velocity of the torso (centre); \
26: angular velocity: y-coordinate angular velocity of the torso (centre); \
27: angular velocity: z-coordinate angular velocity of the torso (centre); \
28: angular velocity: z-coordinate of angular velocity of the abdomen (in lower_waist); \
29: angular velocity: y-coordinate of angular velocity of the abdomen (in lower_waist); \
30: angular velocity: x-coordinate of angular velocity of the abdomen (in pelvis); \
31: angular velocity: x-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh); \
32: angular velocity: z-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh); \
33: angular velocity: y-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh); \
34: angular velocity: angular velocity of the angle between right hip and the right shin (in right_knee); \
35: angular velocity: x-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh); \
36: angular velocity: z-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh); \
37: angular velocity: y-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh); \
38: angular velocity: angular velocity of the angle between left hip and the left shin (in left_knee); \
39: angular velocity: coordinate-1 (multi-axis) of the angular velocity of the angle between torso and right arm (in right_upper_arm); \
40: angular velocity: coordinate-2 (multi-axis) of the angular velocity of the angle between torso and right arm (in right_upper_arm); \
41: angular velocity: angular velocity of the angle between right upper arm and right_lower_arm; \
42: angular velocity: coordinate-1 (multi-axis) of the angular velocity of the angle between torso and left arm (in left_upper_arm); \
43: angular velocity: coordinate-2 (multi-axis) of the angular velocity of the angle between torso and left arm (in left_upper_arm); \
44: angular velocity: angular velocity of the angle between left upper arm and left_lower_arm.\
",
    'Reacher-v4': "The observation is 11 dimensions: \
0: unitless: cosine of the angle of the first arm; \
1: unitless: cosine of the angle of the second arm; \
2: unitless: sine of the angle of the first arm; \
3: unitless: sine of the angle of the second arm; \
4: position: x-coordinate of the target; \
5: position: y-coordinate of the target; \
6: angular velocity: angular velocity of the first arm; \
7: angular velocity: angular velocity of the second arm; \
8: position: x-value of position_fingertip - position_target; \
9: position: y-value of position_fingertip - position_target; \
",
    'Humanoid-v4': "The observation is 376 dimensions, the first 45 of which are about all the position and velocity: \
0: position: z-coordinate of the torso (centre); \
1: angle: w-orientation of the torso (centre); \
2: angle: x-orientation of the torso (centre); \
3: angle: y-orientation of the torso (centre); \
4: angle: z-orientation of the torso (centre); \
5: angle: z-angle of the abdomen (in lower_waist); \
6: angle: y-angle of the abdomen (in lower_waist); \
7: angle: x-angle of the abdomen (in pelvis); \
8: angle: x-coordinate of angle between pelvis and right hip (in right_thigh); \
9: angle: z-coordinate of angle between pelvis and right hip (in right_thigh); \
10: angle: y-coordinate of angle between pelvis and right hip (in right_thigh); \
11: angle: angle between right hip and the right shin (in right_knee); \
12: angle: x-coordinate of angle between pelvis and left hip (in left_thigh); \
13: angle: z-coordinate of angle between pelvis and left hip (in left_thigh); \
14: angle: y-coordinate of angle between pelvis and left hip (in left_thigh); \
15: angle: angle between left hip and the left shin (in left_knee); \
16: angle: coordinate-1 (multi-axis) angle between torso and right arm (in right_upper_arm); \
17: angle: coordinate-2 (multi-axis) angle between torso and right arm (in right_upper_arm); \
18: angle: angle between right upper arm and right_lower_arm; \
19: angle: coordinate-1 (multi-axis) angle between torso and left arm (in left_upper_arm); \
20: angle: coordinate-2 (multi-axis) angle between torso and left arm (in left_upper_arm); \
21: angle: angle between left upper arm and left_lower_arm; \
22: velocity: x-coordinate velocity of the torso (centre); \
23: velocity: y-coordinate velocity of the torso (centre); \
24: velocity: z-coordinate velocity of the torso (centre); \
25: angular velocity: x-coordinate angular velocity of the torso (centre); \
26: angular velocity: y-coordinate angular velocity of the torso (centre); \
27: angular velocity: z-coordinate angular velocity of the torso (centre); \
28: angular velocity: z-coordinate of angular velocity of the abdomen (in lower_waist); \
29: angular velocity: y-coordinate of angular velocity of the abdomen (in lower_waist); \
30: angular velocity: x-coordinate of angular velocity of the abdomen (in pelvis); \
31: angular velocity: x-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh); \
32: angular velocity: z-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh); \
33: angular velocity: y-coordinate of the angular velocity of the angle between pelvis and right hip (in right_thigh); \
34: angular velocity: angular velocity of the angle between right hip and the right shin (in right_knee); \
35: angular velocity: x-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh); \
36: angular velocity: z-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh); \
37: angular velocity: y-coordinate of the angular velocity of the angle between pelvis and left hip (in left_thigh); \
38: angular velocity: angular velocity of the angle between left hip and the left shin (in left_knee); \
39: angular velocity: coordinate-1 (multi-axis) of the angular velocity of the angle between torso and right arm (in right_upper_arm); \
40: angular velocity: coordinate-2 (multi-axis) of the angular velocity of the angle between torso and right arm (in right_upper_arm); \
41: angular velocity: angular velocity of the angle between right upper arm and right_lower_arm; \
42: angular velocity: coordinate-1 (multi-axis) of the angular velocity of the angle between torso and left arm (in left_upper_arm); \
43: angular velocity: coordinate-2 (multi-axis) of the angular velocity of the angle between torso and left arm (in left_upper_arm); \
44: angular velocity: angular velocity of the angle between left upper arm and left_lower_arm.\
",
    'Ant-v4': "The observation is 105 dimensions，the first 27 of which are about all the position and velocity: \ \
0: position: z-coordinate of the torso (centre); \
1: angle: w-orientation of the torso (centre); \
2: angle: x-orientation of the torso (centre); \
3: angle: y-orientation of the torso (centre); \
4: angle: z-orientation of the torso (centre); \
5: angle: angle between torso and first link on front left; \
6: angle: angle between the two links on the front left;\
7: angle: angle between torso and first link on front right;\
8: angle: angle between the two links on the front right;\
9: angle: angle between torso and first link on back left;\
10: angle: angle between the two links on the back left;\
11: angle: angle between torso and first link on back right;\
12: angle: angle between the two links on the back right;\
13: velocity: x-coordinate velocity of the torso;\
14: velocity: y-coordinate velocity of the torso;\
15: velocity: z-coordinate velocity of the torso;\
16: angular velocity: x-coordinate angular velocity of the torso;\
17: angular velocity: y-coordinate angular velocity of the torso;\
18: angular velocity: z-coordinate angular velocity of the torso;\
19: angle: angular velocity of angle between torso and front left link;\
20: angle: angular velocity of the angle between front left links;\
21: angle: angular velocity of angle between torso and front right link\
22: angle: angular velocity of the angle between front right links;\
23: angle: angular velocity of angle between torso and back left link;\
24: angle: angular velocity of the angle between back left links;\
25: angle: angular velocity of angle between torso and back right link;\
26: angle: angular velocity of the angle between back right links.\
",
    'Pusher-v4': "The observation is 23 dimensions，\
0: angle : Rotation of the panning the shoulder;\
1: angle : Rotation of the shoulder lifting joint;\
2: angle : Rotation of the shoulder rolling joint;\
3: angle : Rotation of hinge joint that flexed the elbow;\
4: angle : Rotation of hinge that rolls the forearm;\
5: angle : Rotation of flexing the wrist;\
6: angle : Rotation of rolling the wrist;\
7: angular velocity : Rotational velocity of the panning the shoulder;\
8: angular velocity : Rotational velocity of the shoulder lifting joint;\
9: angular velocity : Rotational velocity of the shoulder rolling joint;\
10: angular velocity : Rotational velocity of hinge joint that flexed the elbow;\
11: angular velocity : Rotational velocity of hinge that rolls the forearm;\
12: angular velocity : Rotational velocity of flexing the wrist;\
13: angular velocity : Rotational velocity of rolling the wrist;\
14: position: x-coordinate of the fingertip of the pusher;\
15: position: y-coordinate of the fingertip of the pusher;\
16: position: z-coordinate of the fingertip of the pusher;\
17: position: x-coordinate of the object to be moved;\
18: position: y-coordinate of the object to be moved;\
19: position: z-coordinate of the object to be moved;\
20: velocity: x-coordinate of the goal position of the object;\
21: velocity: y-coordinate of the goal position of the object;\
222: velocity: z-coordinate of the goal position of the object.\
",
}

Action_forms = {
    'HalfCheetah-v4': "The action is 6 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Torque applied on the back thigh rotor;\
1: torque: Torque applied on the back shin rotor;\
2: torque: Torque applied on the back foot rotor;\
3: torque: Torque applied on the front thigh rotor;\
4: torque: Torque applied on the front shin rotor;\
5: torque: Torque applied on the front foot rotor.\
",
    'Walker2d-v4': "The action is 6 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Torque applied on the thigh rotor;\
1: torque: Torque applied on the leg rotor;\
2: torque: Torque applied on the foot rotor;\
3: torque: Torque applied on the left thigh rotor;\
4: torque: Torque applied on the left leg roto;\
5: torque: Torque applied on the left foot rotor.\
",
    'HumanoidStandup-v4': "The action is 17 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Torque applied on the hinge in the y-coordinate of the abdomen;\
1: torque: Torque applied on the hinge in the z-coordinate of the abdomen;\
2: torque: Torque applied on the hinge in the x-coordinate of the abdomen;\
3: torque: Torque applied on the rotor between torso/abdomen and the right hip (x-coordinate);\
4: torque: Torque applied on the rotor between torso/abdomen and the right hip (z-coordinate);\
5: torque: Torque applied on the rotor between torso/abdomen and the right hip (y-coordinate);\
6: torque: Torque applied on the rotor between the right hip/thigh and the right shin;\
7: torque: Torque applied on the rotor between torso/abdomen and the left hip (x-coordinate);\
8: torque: Torque applied on the rotor between torso/abdomen and the left hip (z-coordinate);\
9: torque: Torque applied on the rotor between torso/abdomen and the left hip (y-coordinate);\
10: torque: Torque applied on the rotor between the left hip/thigh and the left shin;\
11: torque: Torque applied on the rotor between the torso and right upper arm (coordinate -1);\
12: torque: Torque applied on the rotor between the torso and right upper arm (coordinate -2);\
13: torque: Torque applied on the rotor between the right upper arm and right lower arm.\
14: torque: Torque applied on the rotor between the torso and left upper arm (coordinate -1);\
15: torque: Torque applied on the rotor between the torso and left upper arm (coordinate -2);\
16: torque: Torque applied on the rotor between the left upper arm and left lower arm.\
",
    'Reacher-v4': "The action is 2 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Torque applied at the first hinge (connecting the link to the point of fixture);\
1: torque: Torque applied at the second hinge (connecting the two links).\
",
    'Humanoid-v4': "The action is 17 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Torque applied on the hinge in the y-coordinate of the abdomen;\
1: torque: Torque applied on the hinge in the z-coordinate of the abdomen;\
2: torque: Torque applied on the hinge in the x-coordinate of the abdomen;\
3: torque: Torque applied on the rotor between torso/abdomen and the right hip (x-coordinate);\
4: torque: Torque applied on the rotor between torso/abdomen and the right hip (z-coordinate);\
5: torque: Torque applied on the rotor between torso/abdomen and the right hip (y-coordinate);\
6: torque: Torque applied on the rotor between the right hip/thigh and the right shin;\
7: torque: Torque applied on the rotor between torso/abdomen and the left hip (x-coordinate);\
8: torque: Torque applied on the rotor between torso/abdomen and the left hip (z-coordinate);\
9: torque: Torque applied on the rotor between torso/abdomen and the left hip (y-coordinate);\
10: torque: Torque applied on the rotor between the left hip/thigh and the left shin;\
11: torque: Torque applied on the rotor between the torso and right upper arm (coordinate -1);\
12: torque: Torque applied on the rotor between the torso and right upper arm (coordinate -2);\
13: torque: Torque applied on the rotor between the right upper arm and right lower arm.\
14: torque: Torque applied on the rotor between the torso and left upper arm (coordinate -1);\
15: torque: Torque applied on the rotor between the torso and left upper arm (coordinate -2);\
16: torque: Torque applied on the rotor between the left upper arm and left lower arm.\
",
    'Ant-v4': "The action is 8 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Torque applied on the rotor between the torso and back right hip;\
1: torque: Torque applied on the rotor between the back right two links;\
2: torque: Torque applied on the rotor between the torso and front left hip;\
3: torque: Torque applied on the rotor between the front left two links;\
4: torque: Torque applied on the rotor between the torso and front right hip;\
5: torque: Torque applied on the rotor between the front right two links;\
6: torque: Torque applied on the rotor between the torso and back left hip;\
7: torque: Torque applied on the rotor between the back left two links.\
",
    'Pusher-v4': "The action is 7 dimensions. An action represents the torques applied at the hinge joints.\
0: torque: Rotation of the panning the shoulder;\
1: torque: Rotation of the shoulder lifting joint;\
2: torque: Rotation of the shoulder rolling joint;\
3: torque: Rotation of hinge joint that flexed the elbow;\
4: torque: Rotation of hinge that rolls the forearm;\
5: torque: Rotation of flexing the wrist;\
6: torque: Rotation of rolling the wrist.\
"
}


class Mujoco_prompt(Base_prompt):
    def __init__(self, map_name='HalfCheetah-v4', factor=True) -> None:
        super().__init__(map_name)
        import gymnasium as gym
        self.env = gym.make(map_name)  # , exclude_current_positions_from_observation=False)
        self.obs, _ = self.env.reset()
        self.action = self.env.action_space.sample()
        self.task_description = f"TASK: {Task_descriptions[map_name]}\n"
        self.state_form = f"OBSERVATION FORM: {State_forms[map_name]}\n"
        self.action_form = f"ACTION FORM: {Action_forms[map_name]}\n"
        self.role_instruction = factor_role_instrutor if factor else direct_role_instrutor


class Mujoco_graph_prompt(Base_prompt):
    def __init__(self, map_name='HalfCheetah-v4') -> None:
        super().__init__(map_name, factor=False)
        import gymnasium as gym
        self.env = gym.make(map_name)
        self.obs, _ = self.env.reset()
        self.action = self.env.action_space.sample()
        self.task_description = f"TASK: {Task_descriptions[map_name]}\n"
        self.state_form = f"OBSERVATION FORM: {State_forms[map_name]}\n"
        self.action_form = f"ACTION FORM: {Action_forms[map_name]}\n"
        self.role_instruction = graph_role_instructor

    def get_message(self):
        """获取用于图结构生成的提示消息"""
        message = []
        content = (self.task_description +
                   self.state_form +
                   self.action_form +
                   self.role_instruction)
        message.append({'role': 'user', 'content': content})
        return message
