import torch
import dqn
import pendulum_cart as pc
import config
import matplotlib.pyplot as plt
from pathlib import Path
ROOT= Path(__file__).resolve().parents[2]


run_name= 'pendulum_easy4'
ckpt_file= ROOT / 'resources' / 'rl' / f'{run_name}.pt'

cfg= config.Config(
    train= config.TrainConfig(),
    model=config.ModelConfig(
        depth=1,
        width=64,
        n_observations=4,
        n_actions=3
    )
)

policy_net= dqn.DQN(cfg)
target_net= dqn.DQN(cfg)
# this is just a copy of that, yeah?
target_net.load_state_dict(policy_net.state_dict())

vec_env= pc.PendulumCartAccel(n=1)
env= pc.SingleEnv(vec_env)

opt= torch.optim.AdamW(policy_net.parameters(), lr=cfg.train.lr)

dqn.train(
    policy_net=policy_net,
    target_net=target_net,
    opt=opt,
    run_name=run_name,
    ckpt_file=ckpt_file,
    num_episodes=100,
    cfg=cfg,
    device='cpu',
    env=env,
    save_interval=100,
    announce_interval=50
)
ckpt= torch.load(ckpt_file)
hist= ckpt['loss_history']

plt.plot(hist['episode_returns'])
plt.show()

