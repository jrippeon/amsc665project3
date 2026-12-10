import numpy as np
import torch
import dqn
import pendulum_cart as pc
import config
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path
ROOT= Path(__file__).resolve().parents[2]


ckpt_dir= ROOT / 'resources' / 'rl' 

cfg= config.Config(
    train= config.TrainConfig(
        grad_clip=10
    ),
    model=config.ModelConfig(
        depth=1,
        width=64,
        n_observations=4,
        n_actions=3
    )
)

env= pc.SingleEnv(pc.PendulumCartAccel(n=1))

trainer= dqn.Trainer(cfg, env, 'cpu', 'pendulum_new_reward', ckpt_dir)

if trainer.ckpt_file.exists():
    trainer.load_checkpoint(trainer.best_file)

policy= trainer.policy_net

state, _= env.reset()
print(f'{state}')

fig, ax= plt.subplots()
ax.set_xlim(-2, 2)
ax.set_ylim(-0.5, 1.5)
ax.set_aspect('equal')

mass,= ax.plot([], [], marker='o', color='k', markersize=10)
rod,= ax.plot([], [], color='k')
cart,= ax.plot([], [], marker='s', color='k', markersize=10)
track,= ax.plot([-1, 1], [0, 0], marker='|', color='gray', zorder=-100)
timer= ax.text(-1.8, 1.3, 't =  0', size='large')

# we are only rendering frames when the model takes an action, too lazy to access the substeps
u= 1
def update(frame):
    global u
    env.step(u)
    state= env.obs()[0]
    # t is theta, yeah?
    y, dy, t, dt= state
    cart.set_data([y], [0])
    mx, my= y + pc.L * np.sin(t), pc.L * np.cos(t)
    mass.set_data([mx], [my])
    rod.set_data([y, mx], [0, my])

    time= env.env.t.item() # hope there's only one thing in there
    timer.set_text(f't = {time:>3}')

    u= policy.select_action(state)
    return cart, mass, rod, timer

anim= FuncAnimation(fig, update, interval=int(1000*(env.env.dt)), blit=True, frames=2000)
plt.show()
# anim.save(ckpt_dir / 'pendulum_vid.webm')