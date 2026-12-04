import numpy as np
import molecular_dynamics as md
import torch
import dnet
import training
from sklearn.model_selection import train_test_split
from pathlib import Path
ROOT= Path(__file__).resolve().parents[2]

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
c_train= torch.from_numpy(c_train).float()
c_test= torch.from_numpy(c_test).float()
v_train= torch.from_numpy(v_train).float()
v_test= torch.from_numpy(v_test).float()

MODEL_PARAMS= dict(
    width=25,
    depth=10,
    n=n,
    d=d,
)

HYPERPARAMS= dict(
    n_epochs= 1000,
    batch_size=128,
    lr=1e-3,
    milestones=[200, 400, 600, 800],
    gamma=0.5,
)

### train the model ###
torch.manual_seed(SEED)
model= dnet.DNet(**MODEL_PARAMS)
opt= torch.optim.Adam(model.parameters(), lr=HYPERPARAMS['lr'])
sched= torch.optim.lr_scheduler.MultiStepLR(opt, milestones=HYPERPARAMS['milestones'], gamma=HYPERPARAMS['gamma'])

training.train(
    model=model,
    opt=opt,
    sched=sched,
    model_params=MODEL_PARAMS,
    hyperparams=HYPERPARAMS,
    X_train=c_train,
    Y_train=v_train,
    X_test=c_test,
    Y_test=v_test,
    loss_fn=torch.nn.MSELoss(),
    ckpt_file=ckpt_file,
    info=dict(seed=SEED,run_name=RUN_NAME)
)