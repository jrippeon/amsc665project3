import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import namedtuple, deque
from itertools import count
from dataclasses import asdict
import os
from config import Config
import random
import math




# Transition= namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'terminated'))


# class ReplayMemory():
#     def __init__(self, capacity):
#         self.memory= deque([], maxlen=capacity)

#     def push(self, *args):
#         self.memory.append(Transition(*args))

#     def sample(self, batch_size):
#         return random.sample(self.memory, batch_size)

#     def __len__(self):
#         return len(self.memory)

class ReplayBuffer:
    def __init__(self, capacity, n_obs, device):
        self.capacity, self.device = capacity, device
        self.s    = torch.zeros(capacity, n_obs, device=device)
        self.a    = torch.zeros(capacity, dtype=torch.long, device=device)
        self.r    = torch.zeros(capacity, device=device)
        self.s2   = torch.zeros(capacity, n_obs, device=device)
        self.term = torch.zeros(capacity, device=device)
        self.ptr, self.size = 0, 0

    def push(self, s, a, r, s2, term):                 # same arguments as before
        i = self.ptr
        self.s[i], self.a[i], self.r[i], self.s2[i], self.term[i] = s, a, r, s2, term
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = torch.randint(self.size, (batch_size,), device=self.device)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.term[idx]

    def __len__(self):
        return self.size

    def state_dict(self):
        return {"s": self.s, "a": self.a, "r": self.r, "s2": self.s2, "term": self.term,
                "ptr": self.ptr, "size": self.size}

    def load_state_dict(self, d):
        for k in ("s", "a", "r", "s2", "term"):
            getattr(self, k).copy_(d[k])
        self.ptr, self.size = d["ptr"], d["size"]


class DQN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        layers= []
        layers += [nn.Linear(cfg.model.n_observations, cfg.model.width), nn.ReLU()]
        for _ in range(cfg.model.depth):
            layers += [nn.Linear(cfg.model.width, cfg.model.width), nn.ReLU()]
        layers += [nn.Linear(cfg.model.width, cfg.model.n_actions)]
        self.network= nn.Sequential(*layers)
        self.n_actions= cfg.model.n_actions

    def forward(self, x):
        return self.network(x)

    def select_action(self, state, epsilon=0):
        '''
        Select an action from a given state.
        If epsilon is provided, use epsilon-greedy
        '''
        # explore
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        # greed
        with torch.no_grad():
            return int(self.network(state).argmax(dim=-1))
        


def save_checkpoint(run_name, ckpt_file, policy_net, target_net, opt, episode, cfg, loss_history, replay_memory, steps_done):
    ckpt={
        'run_name': run_name,
        'policy_net': policy_net.state_dict(),
        'target_net': target_net.state_dict(),
        'optimizer': opt.state_dict(),
        'episode': episode,
        'steps_done' : steps_done,
        'loss_history': loss_history,
        'config': asdict(cfg),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'replay_memory' : replay_memory.state_dict()
    }
    tmp= ckpt_file.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    os.replace(tmp, ckpt_file)

### routine to update the model ###
def optimize_model(policy_net, target_net, memory, opt, cfg, device):

    # if we don't have enough memory steps to make up a full batch, don't even try
    # NOTE: the memory is shared ACROSS episodes, so we're not simply giving
    # up if the model consistently dies before we fill the memory in each episode
    if len(memory) < cfg.train.batch_size:
        return

    # sample from the memory
    s, a, r, s2, term= memory.sample(cfg.train.batch_size)
    # s= torch.stack(s)
    # s2= torch.stack(s2)
    # these are just lists of primatives, so we can convert directly
    # a= torch.tensor(a, dtype=torch.long, device=device)
    # r= torch.tensor(r, dtype=torch.float32, device=device)
    # term= torch.tensor(term, dtype=torch.float32, device=device)

    # gather selects the entries in the output vector which correspond to the actions actually taken
    q_sa= policy_net(s).gather(-1, a.unsqueeze(-1)).squeeze(-1)

    with torch.no_grad():
        next_v= target_net(s2).max(dim=-1).values
        # the (1-term) is zero for terminated states, acts as a mask
        target= r + cfg.train.gamma * (1.0 - term) * next_v

    assert q_sa.shape == target.shape
    loss= F.smooth_l1_loss(q_sa, target)

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_value_(policy_net.parameters(), cfg.train.grad_clip)
    opt.step()


# I put the type hints solely so my IDE autocompletes lol (thinking more, that's kinda the only point in Python I guess)
def train(*,policy_net : DQN, target_net : DQN, opt, run_name, ckpt_file, num_episodes, cfg : Config, device, env, save_interval=500, announce_interval=100):
    '''
    Train the model for num_batches steps, 
    '''
    history= dict(epsisode=[], loss=[], episode_returns=[])
    start_episode= 0
    steps_done= 0
    memory= ReplayBuffer(cfg.train.replay_memory_length, cfg.model.n_observations, device)

    ### load previous checkpoint, if it exists ###

    if ckpt_file.exists():
        print(f'Loading weights from {ckpt_file}')
        ckpt= torch.load(ckpt_file, map_location=device)
        assert run_name == ckpt['run_name'], f'Checkpoint is for run "{ckpt["run_name"]}", not "{run_name}"!'

        cfg= Config.from_dict(ckpt['config'])
        policy_net.load_state_dict(ckpt['policy_net'])
        target_net.load_state_dict(ckpt['target_net'])
        opt.load_state_dict(ckpt['optimizer'])
        memory.load_state_dict(ckpt['replay_memory'])
        start_episode= ckpt['episode']
        steps_done= ckpt['steps_done']
        history= ckpt['loss_history']

    ### Actual training loop ###

    policy_net.train()


    # this will track the average return between announcements
    avg_return= 0.0
    avg_length= 0
    for episode in range(start_episode, start_episode + num_episodes):
        obs, _= env.reset() # matches the Gymnasium API
        state= torch.as_tensor(obs, dtype=torch.float32, device=device)

        ep_return= 0.0
        # run an episode until it terminates
        for t in count():
            # compute the epsilon according to our annealing schedule
            # (could de-hardcode this, but I doubt I will bother)
            eps= cfg.train.eps_end + (cfg.train.eps_init - cfg.train.eps_end) * math.exp(-steps_done / cfg.train.eps_decay)
            steps_done += 1

            # pick our next action
            action= policy_net.select_action(state, eps)

            # compute the next state
            obs, reward, terminated, truncated, _ = env.step(action)

            # update the reward
            ep_return += float(reward)

            # update our memory
            next_state= torch.as_tensor(obs, dtype=torch.float32, device=device)
            memory.push(state, action, float(reward), next_state, bool(terminated))

            # actually take the step
            state= next_state

            # perform optimization
            optimize_model(policy_net, target_net, memory, opt, cfg, device)

            # soft target update θ' <--- τθ + (1-τ)θ', where θ and θ' are policy and target weights
            target_state_dict= target_net.state_dict()
            policy_state_dict= policy_net.state_dict()
            for key in policy_state_dict:
                target_state_dict[key]= policy_state_dict[key] * cfg.train.tau + target_state_dict[key] * (1 - cfg.train.tau)
            target_net.load_state_dict(target_state_dict)

            if terminated or truncated:
                history['episode_returns'].append(ep_return)
                avg_return+= ep_return
                ep_return= 0
                avg_length+= t+1
                if (episode + 1)% announce_interval == 0:
                    print(f'Episode {episode: <4}: Average length {avg_length / announce_interval: <4} steps, Average return {avg_return / announce_interval}')
                    avg_length, avg_return= 0, 0.0
                break

        if episode % save_interval == 0 or episode == start_episode + num_episodes - 1:
            print(f'Episode {episode:<4}, saving checkpoint to {ckpt_file}')
            save_checkpoint(run_name, ckpt_file, policy_net, target_net, opt, episode+1, cfg, history, memory, steps_done)