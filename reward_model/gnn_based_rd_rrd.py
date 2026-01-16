import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import swanlab
from .gnn_based_module import GNN_Reward_Model

class GNN_RDRewardDecomposer(nn.Module):
    def __init__(self, args):
        super(GNN_RDRewardDecomposer, self).__init__()
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"GNN_RDRewardDecomposer 初始化在设备: {self.device}")

        env_name = getattr(args, 'env', 'HalfCheetah-v4')
        input_dim = getattr(args, 'obs_dim', 0) * 2 + getattr(args, 'action_dim', 0)
        if input_dim == 0:
            input_dim = 40
            print(f"警告: 无法获取输入维度，使用默认值 {input_dim}")

        self.reward_model = GNN_Reward_Model(
            input_dim=input_dim,
            graph_definition_path=getattr(args, 'graph_definition_path', None),
            env_name=env_name,
            use_gat=getattr(args, 'use_gat', True)
        )
        self.reward_model.to(self.device)
        self.optimizer = torch.optim.Adam(list(self.reward_model.parameters()), lr=3e-4)
        self.loss_fn = nn.MSELoss(reduction='mean')

    def forward(self, states, actions, next_states=None):
        try:
            states = states.to(self.device)
            actions = actions.to(self.device)
            if next_states is not None:
                next_states = next_states.to(self.device)
                state_diff = states - next_states
                combined_input = torch.cat([states, actions, state_diff], dim=-1)
            else:
                combined_input = torch.cat([states, actions], dim=-1)

            rewards = self.reward_model(combined_input)

            if len(rewards.shape) < 3 and len(states.shape) == 3:
                rewards = rewards.unsqueeze(-1)

            return rewards

        except Exception as e:
            print(f"GNN_RDRewardDecomposer forward出错: {e}")
            raise

    def update(self, states, actions, next_states, episode_return, episode_length, immediate_rewards=None):
        try:
            episode_return = episode_return.to(self.device)
            episode_length = episode_length.to(self.device)
            if immediate_rewards is not None:
                immediate_rewards = immediate_rewards.to(self.device)

            self.optimizer.zero_grad()
            rewards = self.forward(states, actions, next_states)

            if len(rewards.shape) == 2:
                rewards = rewards.unsqueeze(-1)

            for i in range(rewards.shape[0]):
                length = int(episode_length[i].item() if hasattr(episode_length[i], 'item') else episode_length[i])
                if length < rewards.shape[1]:
                    rewards[i, length:] = 0

            pred_returns = rewards.sum(dim=1).reshape(-1)

            safe_episode_length = torch.clamp(episode_length.reshape(-1), min=1)

            pred_returns_normalized = pred_returns / safe_episode_length
            episode_return_normalized = episode_return.reshape(-1) / safe_episode_length

            episode_loss = self.loss_fn(pred_returns_normalized, episode_return_normalized)

            if immediate_rewards is not None:
                if len(immediate_rewards.shape) == 2:
                    immediate_rewards = immediate_rewards.unsqueeze(-1)

                immediate_loss = self.loss_fn(rewards, immediate_rewards)
                loss = episode_loss
                loss_components = {
                    'total_loss': loss.item(),
                    'episode_loss': episode_loss.item(),
                    'immediate_loss': immediate_loss.item()
                }
            else:
                loss = episode_loss
                loss_components = {
                    'total_loss': loss.item(),
                    'episode_loss': episode_loss.item()
                }

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.reward_model.parameters(), max_norm=1.0)
            self.optimizer.step()

            return loss.item()

        except Exception as e:
            print(f"GNN_RDRewardDecomposer update出错: {e}")
            raise

    def batch_update(self, trajectories, optimizer=None):
        try:
            if optimizer is None:
                optimizer = self.optimizer

            states = torch.cat([traj['states'] for traj in trajectories], dim=0)
            actions = torch.cat([traj['actions'] for traj in trajectories], dim=0)
            next_states = torch.cat([traj['next_states'] for traj in trajectories], dim=0) if 'next_states' in trajectories[0] else None

            episode_returns = []
            episode_lengths = []
            immediate_rewards_list = []

            for traj in trajectories:
                episode_return = traj['rewards'].sum().unsqueeze(0)
                episode_returns.append(episode_return)

                episode_length = torch.tensor([traj['rewards'].shape[0]], device=self.device)
                episode_lengths.append(episode_length)

                immediate_rewards_list.append(traj['rewards'])

            episode_returns = torch.cat(episode_returns, dim=0)
            episode_lengths = torch.cat(episode_lengths, dim=0)
            immediate_rewards = torch.cat(immediate_rewards_list, dim=0)

            return self.update(states, actions, next_states, episode_returns, episode_lengths, immediate_rewards)

        except Exception as e:
            print(f"GNN_RDRewardDecomposer batch_update出错: {e}")
            raise

class GNN_RRDRewardDecomposer(nn.Module):
    def __init__(self, args):
        super(GNN_RRDRewardDecomposer, self).__init__()
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"GNN_RRDRewardDecomposer 初始化在设备: {self.device}")

        self.K = getattr(args, 'rrd_k', 64)
        print(f"RRD采样参数 K = {self.K}")

        env_name = getattr(args, 'env', 'HalfCheetah-v4')
        input_dim = getattr(args, 'obs_dim', 0) * 2 + getattr(args, 'action_dim', 0)
        if input_dim == 0:
            input_dim = 60
            print(f"警告: 无法获取输入维度，使用默认值 {input_dim}")

        self.reward_model = GNN_Reward_Model(
            input_dim=input_dim,
            graph_definition_path=getattr(args, 'graph_definition_path', None),
            env_name=env_name,
            use_gat=getattr(args, 'use_gat', True)
        )
        self.reward_model.to(self.device)

        self.optimizer = torch.optim.Adam(self.reward_model.parameters(), lr=3e-4)
        self.loss_fn = nn.MSELoss(reduction='mean')

    def forward(self, states, actions, next_states=None):
        try:
            states = states.to(self.device)
            actions = actions.to(self.device)
            if next_states is not None:
                next_states = next_states.to(self.device)
                state_diff = states - next_states
                combined_input = torch.cat([states, actions, state_diff], dim=-1)
            else:
                combined_input = torch.cat([states, actions], dim=-1)

            rewards = self.reward_model(combined_input)

            if len(rewards.shape) < 3 and len(states.shape) == 3:
                rewards = rewards.unsqueeze(-1)

            return rewards

        except Exception as e:
            print(f"GNN_RRDRewardDecomposer forward出错: {e}")
            raise

    def update(self, states, actions, next_states, episode_return, episode_length, immediate_rewards=None):
        try:
            episode_return = episode_return.to(self.device)
            episode_length = episode_length.to(self.device)
            if immediate_rewards is not None:
                immediate_rewards = immediate_rewards.to(self.device)

            self.optimizer.zero_grad()
            rewards = self.forward(states, actions, next_states)

            if len(rewards.shape) == 2:
                rewards = rewards.unsqueeze(-1)

            sampled_rewards = []
            var_coef = []

            for i in range(rewards.shape[0]):
                length = max(1, int(episode_length[i].item() if hasattr(episode_length[i], 'item') else episode_length[i]))

                try:
                    sampled_steps = np.random.choice(length, self.K, replace=True)
                    sampled_reward = rewards[i, sampled_steps]

                    if len(sampled_reward.shape) == 1:
                        sampled_reward = sampled_reward.unsqueeze(-1)

                    sampled_rewards.append(sampled_reward)
                    var_coef.append(1.0 - min(self.K, length) / length)
                except Exception as inner_e:
                    print(f"采样第{i}个轨迹时出错: {inner_e}")
                    raise

            sampled_rewards = torch.stack(sampled_rewards, dim=0)

            try:
                if sampled_rewards.shape[1] > 1:
                    mean_rewards = torch.mean(sampled_rewards, dim=1, keepdim=True)
                    squared_diff = torch.square(sampled_rewards - mean_rewards)
                    sampled_rewards_var = torch.sum(squared_diff, dim=1) / (sampled_rewards.shape[1] - 1)
                    sampled_rewards_var = torch.mean(
                        sampled_rewards_var.squeeze() * torch.tensor(var_coef, device=self.device) / self.K)
                else:
                    sampled_rewards_var = torch.tensor(0.0, device=self.device)
            except Exception as var_e:
                print(f"计算方差项时出错: {var_e}")
                raise

            pred_returns = sampled_rewards.mean(dim=1).reshape(-1)

            safe_episode_length = torch.clamp(episode_length.reshape(-1), min=1)
            episode_return_normalized = episode_return.reshape(-1) / safe_episode_length

            loss = self.loss_fn(pred_returns, episode_return_normalized)

            if hasattr(self.args, 'rrd_unbiased') and self.args.rrd_unbiased:
                loss = loss - sampled_rewards_var

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.reward_model.parameters(), max_norm=1.0)
            self.optimizer.step()

            return loss.item()

        except Exception as e:
            print(f"GNN_RRDRewardDecomposer update出错: {e}")
            raise

    def batch_update(self, trajectories, optimizer=None):
        try:
            if optimizer is None:
                optimizer = self.optimizer

            states = torch.cat([traj['states'] for traj in trajectories], dim=0)
            actions = torch.cat([traj['actions'] for traj in trajectories], dim=0)
            next_states = torch.cat([traj['next_states'] for traj in trajectories], dim=0) if 'next_states' in trajectories[0] else None

            episode_returns = []
            episode_lengths = []
            immediate_rewards_list = []

            for traj in trajectories:
                episode_return = traj['rewards'].sum().unsqueeze(0)
                episode_returns.append(episode_return)

                episode_length = torch.tensor([traj['rewards'].shape[0]], device=self.device)
                episode_lengths.append(episode_length)

                immediate_rewards_list.append(traj['rewards'])

            episode_returns = torch.cat(episode_returns, dim=0)
            episode_lengths = torch.cat(episode_lengths, dim=0)
            immediate_rewards = torch.cat(immediate_rewards_list, dim=0) if immediate_rewards_list else None

            return self.update(states, actions, next_states, episode_returns, episode_lengths, immediate_rewards)

        except Exception as e:
            print(f"GNN_RRDRewardDecomposer batch_update出错: {e}")
            raise