import torch
import dqn
import pendulum_cart as pc
import config
import matplotlib.pyplot as plt
from pathlib import Path
ROOT= Path(__file__).resolve().parents[2]


ckpt_dir= ROOT / 'resources' / 'rl' 

cfg= config.Config(
    train= config.TrainConfig(
        grad_clip=10
    ),
    model=config.ModelConfig(
        depth=2,
        width=64,
        n_observations=4,
        n_actions=3
    )
)

env= pc.SingleEnv(pc.PendulumCartAccel(n=1))

trainer= dqn.Trainer(cfg, env, 'cpu', '2_layers', ckpt_dir)

if trainer.ckpt_file.exists():
    trainer.load_checkpoint(trainer.ckpt_file)

trainer.train(num_episodes=600, print_interval=50, save_interval=300, eval_interval=50)



plt.plot(trainer.history['episode_returns'])
plt.show()

