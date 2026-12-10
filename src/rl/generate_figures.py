import numpy as np
import torch
import matplotlib.pyplot as plt
import config
import pendulum_cart as pc
import dqn
from pathlib import Path
ROOT= Path(__file__).resolve().parents[2]
fig_dir= ROOT / 'writeup' / 'figures'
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

state, _= env.reset()

# ### show the setup

# fig, ax= plt.subplots()
# ax.set_xlim(-(pc.TRACK_SIZE+pc.L), (pc.TRACK_SIZE+pc.L))
# ax.set_ylim(-0.5 * pc.L, pc.L*1.5)
# ax.set_aspect('equal')

# mass,= ax.plot([], [], marker='o', color='k', markersize=10)
# rod,= ax.plot([], [], color='k')
# cart,= ax.plot([], [], marker='s', color='k', markersize=10)
# track,= ax.plot([-pc.TRACK_SIZE, pc.TRACK_SIZE], [0, 0], marker='|', color='gray', zorder=-100)
# timer= ax.text(0, pc.L*1.2, 'step =  0', size='large')
# kill_height= pc.L * np.cos(env.env.kill_threshold)
# kill_line= ax.plot([-(pc.TRACK_SIZE + pc.L), (pc.TRACK_SIZE + pc.L)], [kill_height, kill_height], alpha=0.5, linestyle='--', color='r')


# # t is theta, yeah?
# y, dy, t, dt= state
# cart.set_data([y], [0])
# mx, my= y + pc.L * np.sin(t), pc.L * np.cos(t)
# mass.set_data([mx], [my])
# rod.set_data([y, mx], [0, my])

# time= env.env.t.item() # hope there's only one thing in there
# timer.set_text(f'step = {time:>3}')

# # plt.show()

# ### superimpose the reward function

# x= np.linspace(-pc.TRACK_SIZE, pc.TRACK_SIZE, 250)
# reward= env.env.reward(torch.from_numpy(x[..., None])).numpy()

# # we need an extra dimension at the end, it indexes at zero anyway so it's fine
# ax.plot(x, reward, color='y')
# plt.show()

### show the results of the training process

run= '2_layers'

trainer= dqn.Trainer(cfg, env, 'cpu', run,ckpt_dir)
trainer.load_checkpoint(trainer.ckpt_file)

hist= trainer.history

episode_return= hist['episode_returns']
filter_len= 50
moving_average= np.convolve(episode_return, np.ones(filter_len)/filter_len, 'valid')

fig, ax= plt.subplots()
ax.plot(episode_return, linestyle='', marker='o', markersize=3)
ax.plot(moving_average, linestyle='-')
ax.set(
    xlabel='episode',
    ylabel='total reward'
)
fig.savefig(fig_dir / f'rl_episode_reward_{run}.pdf')

plt.show()