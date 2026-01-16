import torch
from torch import nn
import numpy as np
import torch.nn.functional as F
import swanlab
from torch.distributions import Beta, Normal
from .module import Reward_Model
from .chat_with_deepseek import callgpt
from prompt_template import Mujoco_prompt
import os
import json
from .rrd import RRDRewardDecomposer
from .RD import RDRewardDecomposer

class LLMRewardDecomposer(RRDRewardDecomposer):
    def __init__(self, args):
        super(LLMRewardDecomposer, self).__init__(args)
        self.args = args
        self.K = self.args.rrd_k
        self.rd_save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),self.args.llm_response_dir, self.args.env, str(self.args.seed))
        self.id = 0
        self.prompt = Mujoco_prompt(self.args.env)
        self.load_rd_functions()
        self.get_factor_num()

        self.reward_model = Reward_Model(input_dim=self.factor_num)
        self.reward_model.to('cuda')

        self.optimizer = torch.optim.Adam(self.reward_model.parameters(), lr=3e-4)
        self.loss_fn = nn.MSELoss(reduction='mean')

    def load_rd_functions(self):
        if not os.path.exists(self.rd_save_dir):
            os.makedirs(self.rd_save_dir)
        while not os.path.exists(os.path.join(self.rd_save_dir, f'response_{self.id}.npy')):
            callgpt(self.args.env, self.rd_save_dir,  True, self.id, n=self.args.llm_n, port=self.args.port, seed=self.args.seed, factor=(not self.args.direct_generate))

        rd_responses = np.load(os.path.join(self.rd_save_dir, f'response_{self.id}.npy'), allow_pickle=True)
        rd_functions = []
        for i in range(len(rd_responses)):
            func = json.loads(rd_responses[i])['Functions']
            rd_functions.append(func)
        self.rd_functions = rd_functions

    def get_factor_num(self):
        self.factor_num = np.load(os.path.join(self.rd_save_dir, f'factor_num_{self.id}.npy'), allow_pickle=True)

    def func_forward(self, states, actions, next_states):
        func = self.rd_functions[0]
        device = states.device
        raw_shape = states.shape
        states = states.cpu().numpy().reshape(-1,states.shape[-1])
        actions = actions.cpu().numpy().reshape(-1,actions.shape[-1])
        next_states = next_states.cpu().numpy().reshape(-1,states.shape[-1])
        namespace = {}
        exec(func,namespace)
        evaluation_func = namespace['evaluation_func']
        factor_scores = evaluation_func(states, actions)#, next_states)
        cat_factor_scores = np.concatenate(factor_scores, axis=-1)#bs,nfactors
        if len(raw_shape) == 3:
            tensor_scores = torch.FloatTensor(cat_factor_scores).to(device).reshape(raw_shape[0], raw_shape[1], -1)
        else:
            tensor_scores = torch.FloatTensor(cat_factor_scores).to(device).reshape(raw_shape[0], -1)
        return tensor_scores
    
    def forward(self, states, actions, next_states):
        states = self.func_forward(states, actions, next_states)
        if self.args.direct_generate:
            rewards = states
        else:
            rewards = self.reward_model(states)#bs,t,-1 -> bs,t,1
        return rewards
        
    def update(self, traj_state, traj_action, traj_next_state, traj_episode_return, traj_episode_length):
        # 调用父类的update方法，但使用我们自己的forward方法生成的奖励
        states, actions, next_states, episode_return, episode_length = traj_state, traj_action, traj_next_state, traj_episode_return, traj_episode_length
        self.optimizer.zero_grad()
        
        # 使用我们自己的forward方法生成奖励
        rewards = self.forward(states, actions, next_states)
        
        # 从父类的update方法中借鉴采样逻辑
        sampled_rewards = []
        var_coef = []
        for i in range(rewards.shape[0]):
            local_episode_length = int(episode_length[i].item())
            sampled_steps = np.random.choice(local_episode_length, self.K, replace=self.K>local_episode_length)
            sampled_rewards.append(rewards[i,sampled_steps])
            
            var_coef.append(1.0-self.K/local_episode_length)
        
        sampled_rewards = torch.stack(sampled_rewards, dim=0)#bs,k,1
        
        sampled_rewards_var = torch.sum(torch.square(sampled_rewards - torch.mean(sampled_rewards, dim=1, keepdim=True)), dim=1)/(self.K-1)#bs,1
        sampled_rewards_var = torch.mean(sampled_rewards_var.squeeze() * torch.tensor(var_coef).to(sampled_rewards_var.device) / self.K)
        
        pred_returns = sampled_rewards.mean(dim=1).reshape(-1)
        episode_return = episode_return.reshape(-1)/episode_length.reshape(-1)
        
        # 确保设备匹配
        if pred_returns.device != episode_return.device:
            episode_return = episode_return.to(pred_returns.device)
        
        loss = self.loss_fn(pred_returns, episode_return)
        if hasattr(self.args, 'rrd_unbiased') and self.args.rrd_unbiased:
            loss = loss - sampled_rewards_var
        loss.backward()
        self.optimizer.step()
        return loss.item()

class LLMRDRewardDecomposer(RDRewardDecomposer):
    def __init__(self, args):
        super(LLMRDRewardDecomposer, self).__init__(args)
        self.args = args
        self.K = self.args.rrd_k
        self.rd_save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),self.args.llm_response_dir, self.args.env, str(self.args.seed))
        self.id = 0
        self.prompt = Mujoco_prompt(self.args.env)
        self.load_rd_functions()
        self.get_factor_num()

        self.reward_model = Reward_Model(input_dim=self.factor_num)
        self.reward_model.to('cuda')

        self.optimizer = torch.optim.Adam(self.reward_model.parameters(), lr=3e-4)
        self.loss_fn = nn.MSELoss(reduction='mean')

    def load_rd_functions(self):
        if not os.path.exists(self.rd_save_dir):
            os.makedirs(self.rd_save_dir)
        while not os.path.exists(os.path.join(self.rd_save_dir, f'response_{self.id}.npy')):
            callgpt(self.args.env, self.rd_save_dir,  True, self.id, n=self.args.llm_n, port=self.args.port, seed=self.args.seed)

        rd_responses = np.load(os.path.join(self.rd_save_dir, f'response_{self.id}.npy'), allow_pickle=True)
        rd_functions = []
        for i in range(len(rd_responses)):
            func = json.loads(rd_responses[i])['Functions']
            rd_functions.append(func)
        print("all function", rd_functions)
        self.rd_functions = rd_functions

    def get_factor_num(self):
        self.factor_num = np.load(os.path.join(self.rd_save_dir, f'factor_num_{self.id}.npy'), allow_pickle=True)

    def func_forward(self, states, actions, next_states):
        func = self.rd_functions[0]
        device = states.device
        raw_shape = states.shape
        states = states.cpu().numpy().reshape(-1,states.shape[-1])
        actions = actions.cpu().numpy().reshape(-1,actions.shape[-1])
        next_states = next_states.cpu().numpy().reshape(-1,states.shape[-1])


        namespace = {}
        exec(func,namespace)
        evaluation_func = namespace['evaluation_func']
        factor_scores = evaluation_func(states, actions)#, next_states)
        cat_factor_scores = np.concatenate(factor_scores, axis=-1)#bs,nfactors
        if len(raw_shape) == 3:
            tensor_scores = torch.FloatTensor(cat_factor_scores).to(device).reshape(raw_shape[0], raw_shape[1], -1)
        else:
            tensor_scores = torch.FloatTensor(cat_factor_scores).to(device).reshape(raw_shape[0], -1)
        return tensor_scores

    def forward(self, states, actions, next_states):
        states = self.func_forward(states, actions, next_states)
        rewards = self.reward_model(states)#bs,t,-1 -> bs,t,1
        return rewards
        
    def update(self, traj_state, traj_action, traj_next_state, traj_episode_return, traj_episode_length):
        # 直接调用父类的update方法，它已经能够处理我们生成的奖励
        states, actions, next_states, episode_return, episode_length = traj_state, traj_action, traj_next_state, traj_episode_return, traj_episode_length
        self.optimizer.zero_grad()
        
        # 使用我们自己的forward方法生成奖励
        rewards = self.forward(states, actions, next_states)
        
        # 从父类的update方法中借鉴处理逻辑
        for i in range(rewards.shape[0]):
            rewards[i,int(episode_length[i].item()):] = 0
        
        pred_returns = rewards.sum(dim=1).reshape(-1)/episode_length.reshape(-1)
        episode_return = episode_return.reshape(-1)/episode_length.reshape(-1)
        
        # 确保设备匹配
        if pred_returns.device != episode_return.device:
            episode_return = episode_return.to(pred_returns.device)
        
        loss = self.loss_fn(pred_returns, episode_return)
        loss.backward()
        self.optimizer.step()
        return loss.item()