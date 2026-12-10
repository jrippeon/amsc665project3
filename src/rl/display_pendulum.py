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
        depth=2,
        width=64,
        n_observations=4,
        n_actions=3
    )
)

# max steps 50 just to make each run a little shorter
env= pc.SingleEnv(pc.PendulumCartAccel(n=1, max_steps=100))

trainer= dqn.Trainer(cfg, env, 'cpu', '2_layers', ckpt_dir)

if trainer.ckpt_file.exists():
    trainer.load_checkpoint(trainer.best_file)

policy= trainer.policy_net

state, _= env.reset()

fig, ax= plt.subplots()
ax.set_xlim(-(pc.TRACK_SIZE+pc.L), (pc.TRACK_SIZE+pc.L))
ax.set_ylim(-0.5 * pc.L, pc.L*1.5)
ax.set_aspect('equal')

mass,= ax.plot([], [], marker='o', color='k', markersize=10)
rod,= ax.plot([], [], color='k')
cart,= ax.plot([], [], marker='s', color='k', markersize=10)
track,= ax.plot([-pc.TRACK_SIZE, pc.TRACK_SIZE], [0, 0], marker='|', color='gray', zorder=-100)
timer= ax.text(0, pc.L*1.2, 'step =  0', size='large')
kill_height= pc.L * np.cos(env.env.kill_threshold)
kill_line= ax.plot([-(pc.TRACK_SIZE + pc.L), (pc.TRACK_SIZE + pc.L)], [kill_height, kill_height], alpha=0.5, linestyle='--', color='r')

u= 1
def update(frame):
    global state, u
    # complete hack for higher framerate, only do actual steps occasionally
    substep= frame % env.env.substeps
    if substep == 0:
        env.step(u)
        state= env.obs()[0]
    else:
        state= env.env.rk4(state, env.env.accelerations[u])

    # t is theta, yeah?
    y, dy, t, dt= state
    cart.set_data([y], [0])
    mx, my= y + pc.L * np.sin(t), pc.L * np.cos(t)
    mass.set_data([mx], [my])
    rod.set_data([y, mx], [0, my])

    time= env.env.t.item() # hope there's only one thing in there
    timer.set_text(f'step = {time:>3}')
    # only update the control when we got a "real" update
    if substep == 0:
        u= policy.select_action(state)
    return cart, mass, rod, timer

anim= FuncAnimation(fig, update, interval=int(1000*(env.env.h)), blit=True, frames=2000)
plt.show()
# anim.save(ckpt_dir / 'pendulum_vid.webm')