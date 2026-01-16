## Code for MuJoCo
The LaRe code for the MuJoCo locomotion benchmark is based on the implementation of TD3. 
We utilize tasks provided by [Gymnasium](https://gymnasium.farama.org/environments/mujoco/). 
The implementations of SAC and PPO are adapted from [DRL-code-pytorch](https://github.com/Lizhi-sjtu/DRL-code-pytorch).

### Installation

```shell
# python 3.8.19
pip install -r requirements.txt
```

### Training

```
python main.py --policy={policy} --env={env} --rd_method={rd_method}
```

**policy**: [TD3, SAC, DDPG]. If using PPO as the policy, execute `ppo_main.py` instead.

**env**: [Reacher-v4, HalfCheetah-v4, Walker2d-v4, HumanoidStandup-v4,Humanoid-v4, Ant-v4, Pusher-v4]

**rd_method**: [LaRe_RRDu, LaRe_RD, RD, RRD, RRD_unbiased, IRCR, VIB, Diaster,GNN_RD,GNN_RRD]

指定GPU运行：CUDA_VISIBLE_DEVICES=1 python main.py --policy=TD3 --env={env} --rd_method={rd_method} --swanlab_project=GNN-{env} --seed=1
使用密集奖励： CUDA_VISIBLE_DEVICES=1 python main.py --policy=TD3 --env={env} --rd_method={rd_method} --swanlab_project=GNN-{env} --seed=1 --dense_r


CUDA_VISIBLE_DEVICES=1  python main.py --policy=TD3  --env=Walker2d-v4 --rd_method=GNN_RD --seed=1 --temporal_consistency_weight=0 --swanlab_project=Walker2d-v4
CUDA_VISIBLE_DEVICES=1  python main.py --policy=TD3  --env=Walker2d-v4 --rd_method=None --seed=0 --temporal_consistency_weight=0 --swanlab_project=Walker2d-v4 --dense_r
