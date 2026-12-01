import molecular_dynamics as md
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from pathlib import Path
ROOT= Path(__file__).resolve().parents[1]

SEED= 1230849

N= md.N

rng= np.random.default_rng(SEED)

# start near the minimum: hexagon plus center, spacing 2^(1/6)
a = 2**(1/6)
ang = np.arange(6) * np.pi / 3
x = np.concatenate([[0], a*np.cos(ang), [0], a*np.sin(ang)])
# x= rng.random(2*N) * 2 * 5 - 5




fig, ax= plt.subplots()

ax_size= 3

points= ax.plot(x[:N], x[N:], linestyle='', marker='o')[0]
ax.set_xlim(-ax_size, ax_size)
ax.set_ylim(-ax_size, ax_size)
ax.set_aspect('equal')


dt= 1e-4
N_steps= 500
beta= 4


def update(frame):
    global x
    x= md.euler_maruyama_step(x, dt, beta, rng=rng, N_steps=N_steps)
    x= md.recenter(x)
    # x= md.wraparound(x, ax_size)
    points.set_data(x[:N], x[N:])
    # if np.any(np.abs(x) > 10):
    #     print(f'POINT DIED!!!')
    #     print(f'{x=}')
    return points,

ani= FuncAnimation(fig, update, interval=10)


plt.show()


# ################################################################################
# # animate the provided data
# ################################################################################

# N= 7

# x= np.loadtxt(ROOT / 'resources' / 'MALAtrajectory.txt')
# print(f'{x.shape=}')
# fig, ax= plt.subplots()
# lim= 3
# ax.set_xlim(-lim, lim)
# ax.set_ylim(-lim, lim)
# points= ax.plot(x[0, :N], x[0, N:], linestyle='', marker='o')[0]

# def update(frame):
#     points.set_data(x[frame, :N], x[frame, N:])
#     return points

# ani= FuncAnimation(fig, update, interval=16)

# plt.show()