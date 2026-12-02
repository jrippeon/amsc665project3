import numpy as np
import molecular_dynamics as md
import diffusion_map as dmap
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from pathlib import Path
import util
ROOT= Path(__file__).resolve().parents[1]

rng= np.random.default_rng(1234)


### PARAMETERS ###

kmax=2**11
k= 2**9
epsilon= 1
epsilon_values= [1]
p_values= [9]

dataset= 'big'
generate=False

### LOAD DATA ###

if dataset == 'big':

    x= np.loadtxt(ROOT / 'resources' / 'MALAtrajectory.txt')
    c= md.sorted_coord_numbers(x)
    # print(f'{c.shape=}')

elif dataset == 'small':
    # small dataset
    c= np.loadtxt(ROOT / 'resources' / 'LJ7bins_confs.txt')

    # delete zero configurations
    idx_to_keep= (c**2).sum(axis=1) > 1e-10
    c= c[idx_to_keep, :]

if generate:
    d2, idx= dmap.knn(c, kmax)
    np.save(ROOT/'resources' / f'd2{dataset}.npy', d2)
    np.save(ROOT/'resources' / f'idx{dataset}.npy', idx)
    print(f'completed knn generation')

d2= np.load(ROOT /'resources' / f'd2{dataset}.npy', mmap_mode='r')
idx= np.load(ROOT /'resources' / f'idx{dataset}.npy', mmap_mode='r')

# calculate energy
V, dV= md.V_and_dV(x)

# total number of data points
N= d2.shape[0]

for p in p_values:
    k= 2**p
    for epsilon in epsilon_values:
        print(f'k={k}\teps={epsilon}')

        # these were computed for the maximum k, we can just slice like this to get smaller ks
        lam, v= dmap.dmap(d2[:, :k], idx[:, :k], epsilon, tol=1e-6, n_evecs=4)
        # ensure that the axes are the same in every run
        v= util.fix_signs(v)

        # only plot some subset of the points, so the plot doesn't lag
        keep= util.thin_by_grid(v[:, 1:], n_bins=100)

        fig= plt.figure()
        ax= fig.add_subplot(projection='3d')
        ax.set(
            title=f'$\\epsilon={epsilon}, k={k}$',
            xlabel='$v_1$',
            ylabel='$v_2$',
            zlabel='$v_3$',
        )
        ax.view_init(-35, 45, 180)

        ax.scatter(v[keep, 1], v[keep, 2], v[keep, 3], c=V[keep])
        fig.savefig(ROOT / 'writeup' / 'figures' / f'dmap_eps{epsilon}_k{k}.pdf')
    plt.show()