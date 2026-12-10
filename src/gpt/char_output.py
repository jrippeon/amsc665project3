import torch
import train
import matplotlib.pyplot as plt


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



run_name= 'test3'


model, ckpt= train.load_checkpoint(data_dir / f'best_{run_name}.pt', device)






blank_context= torch.zeros((1,1), dtype=torch.long, device=device)


# out= model.generate(blank_context, 5000)
# result= decode(out[0].tolist())
# s= ''.join(result)
# print(s)

history= ckpt['history']


t= history['train_loss']
v= history['val_loss']
step= history['step']

plt.plot(step, t)
plt.plot(step, v)
plt.xlabel('Training step')
plt.ylabel('Loss')
plt.legend(['Train', 'Validation'])
plt.show()


