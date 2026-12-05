import torch
import numpy as np
from config import Config
from model import GPT
import os
from dataclasses import asdict
from pathlib import Path

def save_checkpoint(run_name, path, model, opt, sched, step, cfg, history, best_val):
    ckpt= {
        'run_name': run_name,
        'model': model.state_dict(),
        'optimizer': opt.state_dict(),
        'scheduler': sched.state_dict(), # no scheduler just yet
        'step': step,
        'best_val': best_val,
        'history': history,
        'config': asdict(cfg),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    tmp= path.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    os.replace(tmp, path)

def load_checkpoint(path, device):
    ckpt= torch.load(path, map_location=device)
    cfg= Config.from_dict(ckpt['config'])

    model= GPT(cfg.model).to(device)
    model.load_state_dict(ckpt['model'])
    return model, ckpt

# described as "poor man's data loader" in nanogpt
def get_batch(data_file, cfg : Config, device):
    data= np.memmap(data_file, dtype=np.uint16, mode='r')
    ix= torch.randint(len(data) - cfg.model.block_size, (cfg.train.batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+cfg.model.block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+cfg.model.block_size]).astype(np.int64)) for i in ix])
    if 'cuda' in device:
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model, data_dir, eval_iters, cfg, device):
    out= {}
    model.eval()
    for split in ['train', 'val']:
        losses= torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y= get_batch(data_dir / f'{split}.bin', cfg, device)
            logits, loss= model(X,Y)
            losses[k]= loss.item()
        out[split]= losses.mean()
    model.train()
    return out



def train(model, opt, sched, run_name, data_dir, cfg, device, num_steps, eval_interval, eval_iters):
    history= dict(step=[], train_loss=[], val_loss=[], lr=[])
    start_step= 0
    best_val= float('inf')
    ckpt_file= data_dir / f'ckpt_{run_name}.pt'
    best_file= data_dir / f'best_{run_name}.pt'

    if ckpt_file.exists():
        ckpt= torch.load(ckpt_file, map_location=device)
        cfg= Config.from_dict(ckpt['config'])

        model.load_state_dict(ckpt['model'])

        opt.load_state_dict(ckpt['optimizer'])

        sched.load_state_dict(ckpt['scheduler'])
        start_step= ckpt['step'] + 1
        history= ckpt['history']
        best_val= ckpt['best_val']

    model.train()

    for step in range(start_step, start_step + num_steps):

        # periodically compute the loss and do some stuff
        if step % eval_interval == 0 or step == start_step + num_steps - 1:
            losses= estimate_loss(model, data_dir, eval_iters, cfg, device)
            print(f'STEP: {step: 04d}\t TRAIN: {losses['train']:.4f} VAL: {losses['val']:.4f} LR: {sched.get_last_lr()}')
            history['train_loss'] += [losses['train']]
            history['val_loss'] += [losses['val']]
            history['step'] += [step]
            update_best= False
            if losses['val'] <= best_val:
                best_val= losses['val']
                update_best= True

            save_checkpoint(run_name, ckpt_file, model, opt, sched, step, cfg, history, best_val)
            if update_best:
                save_checkpoint(run_name, best_file, model, opt, sched, step, cfg, history, best_val)

        xb, yb= get_batch(data_dir / 'train.bin', cfg, device)
        _, loss= model(xb, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    

