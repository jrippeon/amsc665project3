import torch
import train

from model import GPT
import config

import pickle
from pathlib import Path
ROOT= Path(__file__).resolve().parents[2]
data_dir= ROOT / 'resources' / 'obrian_dataset'

with open(data_dir / 'meta.pkl', 'rb') as f:
    meta= pickle.load(f)

print(f'vocab_size={meta['vocab_size']}')

def encode(s):
    return [meta['stoi'][c] for c in s]
def decode(l):
    return ''.join([meta['itos'][i] for i in l])

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model_cfg=config.ModelConfig(
        n_layers=4,
        n_heads=4,
        n_embed=128,
        block_size=16,
        vocab_size=meta['vocab_size']
    )
train_cfg=config.TrainConfig(
    batch_size=12,
    max_iters=25,
    lr=1e-3
)
cfg= config.Config(model_cfg, train_cfg)

model= GPT(cfg.model).to(device)

opt= torch.optim.AdamW(model.parameters(), lr=cfg.train.lr)
sched= torch.optim.lr_scheduler.ExponentialLR(opt, cfg.train.gamma)



train.train(model, opt, sched, 'test3', data_dir, cfg, device, 3000, 100, 50)

# blank_context= torch.zeros((1,1), dtype=torch.long, device=device)

# out= model.generate(blank_context, 1000)
# print(decode(out[0].tolist()))
