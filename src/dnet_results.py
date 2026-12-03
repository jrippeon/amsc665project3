import numpy as np
import molecular_dynamics as md
import diffusion_map as dmap
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import util
import torch
import training
import dnet
from pathlib import Path
from sklearn.model_selection import train_test_split
ROOT= Path(__file__).resolve().parents[1]

RUN_NAME= 'improve'
ckpt_file= ROOT / 'resources' / f'dnet_{RUN_NAME}.pt'

SEED= 1234

rng= np.random.default_rng(SEED)

x= np.loadtxt(ROOT / 'resources' / 'MALAtrajectory.txt')
c= md.sorted_coord_numbers(x)

v= np.load(ROOT / 'resources' / 'embedding_e1_k512.npy')

# create train and test sets
N, n= c.shape
d= v.shape[1]
train_fraction= 0.95
c_train, c_test, v_train, v_test, x_train, x_test= train_test_split(c, v, x, train_size=train_fraction, random_state=SEED)
V_test, _= md.V_and_dV(x_test)
c_train= torch.from_numpy(c_train).float()
c_test= torch.from_numpy(c_test).float()
v_train= torch.from_numpy(v_train).float()
v_test= torch.from_numpy(v_test).float()
x_train= torch.from_numpy(x_train).float()
x_test= torch.from_numpy(x_test).float()

model, ck= training.load_checkpoint(ckpt_file, model_class=dnet.DNet)



v_test_model= model(c_test).detach().numpy()
fig, ax= plt.subplots()
ax.semilogy(ck['history']['train_loss'])
ax.semilogy(ck['history']['test_loss'])
plt.show()

fig, ax= plt.subplots(subplot_kw={'projection' : '3d'})
ax.scatter(v_test[:, 0], v_test[:,1], v_test[:,2])
ax.scatter(v_test_model[:, 0], v_test_model[:,1], v_test_model[:,2])
plt.show()
