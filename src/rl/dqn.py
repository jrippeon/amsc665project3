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
        

class Trainer:
    def __init__(self, cfg : Config, env, device, run_name, ckpt_dir):
        self.cfg, self.env, self.device, self.run_name= cfg, env, device, run_name
        self.ckpt_file= ckpt_dir / f'{run_name}.pt'
        self.best_file= ckpt_dir / f'{run_name}_best.pt'

        self.policy_net= DQN(cfg).to(device)
        self.target_net= DQN(cfg).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        self.opt= torch.optim.AdamW(self.policy_net.parameters(), lr=cfg.train.lr)
        self.memory= ReplayBuffer(cfg.train.replay_memory_length, cfg.model.n_observations, device)

        self.history= dict(episode_returns=[], episode_lengths=[], eval_returns=[], eval_episodes=[])

        self.episode= 0
        self.steps_done= 0

        self.eval_length= 50
        self.best_return= -torch.inf

    def save_checkpoint(self, path):
        ckpt={
            'run_name': self.run_name,
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.opt.state_dict(),
            'episode': self.episode,
            'steps_done' : self.steps_done,
            'history': self.history,
            'config': asdict(self.cfg),
            'replay_memory' : self.memory.state_dict()
        }
        tmp= path.with_suffix('.tmp')
        torch.save(ckpt, tmp)
        os.replace(tmp, path)

    def load_checkpoint(self, path):

        if not path.exists():
            raise Exception(f'File {path} does not exist!')

        ckpt= torch.load(path, map_location=self.device)

        if self.run_name != ckpt['run_name']:
            raise Exception(f'Attempted to load checkpoint for run {ckpt['run_name']} to trainer for run {self.run_name}!')

        self.cfg= Config.from_dict(ckpt['config'])
        self.policy_net.load_state_dict(ckpt['policy_net'])
        self.target_net.load_state_dict(ckpt['target_net'])
        self.opt.load_state_dict(ckpt['optimizer'])
        self.memory.load_state_dict(ckpt['replay_memory'])
        self.episode= ckpt['episode']
        self.steps_done= ckpt['steps_done']
        self.history= ckpt['history']

    def optimize_model(self):
        '''
        Run one step of the optimizer.
        '''
        # if we don't have enough memory steps to make up a full batch, don't even try
        # NOTE: the memory is shared ACROSS episodes, so we're not simply giving
        # up if the model consistently dies before we fill the memory in each episode
        if len(self.memory) < self.cfg.train.batch_size:
            return

        # sample from the memory
        s, a, r, s2, term= self.memory.sample(self.cfg.train.batch_size)
        # s= torch.stack(s)
        # s2= torch.stack(s2)
        # these are just lists of primatives, so we can convert directly
        # a= torch.tensor(a, dtype=torch.long, device=device)
        # r= torch.tensor(r, dtype=torch.float32, device=device)
        # term= torch.tensor(term, dtype=torch.float32, device=device)

        # gather selects the entries in the output vector which correspond to the actions actually taken
        q_sa= self.policy_net(s).gather(-1, a.unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            next_v= self.target_net(s2).max(dim=-1).values
            # the (1-term) is zero for terminated states, acts as a mask
            target= r + self.cfg.train.gamma * (1.0 - term) * next_v

        assert q_sa.shape == target.shape
        loss= F.smooth_l1_loss(q_sa, target)

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), self.cfg.train.grad_clip)
        self.opt.step()

    def epsilon(self):
        '''
        Get the current epsilon value.
        '''
        return self.cfg.train.eps_end + (self.cfg.train.eps_init - self.cfg.train.eps_end) * math.exp(-self.steps_done / self.cfg.train.eps_decay) 

    def soft_update(self):
        '''
        soft target update θ' <--- τθ + (1-τ)θ', where θ and θ' are policy and target weights
        '''
        target_state_dict= self.target_net.state_dict()
        policy_state_dict= self.policy_net.state_dict()
        for key in policy_state_dict:
            target_state_dict[key]= policy_state_dict[key] * self.cfg.train.tau + target_state_dict[key] * (1 - self.cfg.train.tau)
        self.target_net.load_state_dict(target_state_dict)


    def simulate_episode(self, learn : bool):
        '''
        Simulate one episode, and return the total reward and number of steps
        '''
        obs, _= self.env.reset()
        state= torch.as_tensor(obs, dtype=torch.float32, device=self.device)

        ep_return= 0.0
        for t in count():
            eps= self.epsilon() if learn else 0.0
            action= self.policy_net.select_action(state, eps)
            obs, reward, terminated, truncated, _ = self.env.step(action)
            ep_return += float(reward)
            next_state= torch.as_tensor(obs, dtype=torch.float32, device=self.device)

            if learn:
                self.steps_done += 1
                self.memory.push(state, action, float(reward), next_state, bool(terminated))
                self.optimize_model()
                self.soft_update()

            state= next_state

            if terminated or truncated:
                return ep_return, t+1

    def evaluate_model(self):
        '''
        Evaluate the model on a number of self.eval_length episodes and average the return.
        '''
        avg_return= 0.0
        for i in range(self.eval_length):
            ret, _= self.simulate_episode(learn=False)
            avg_return += ret
        avg_return /= self.eval_length

        if avg_return > self.best_return:
            print(f'Avg score: {avg_return:0.5f}, Prev best: {self.best_return:0.5f}, saving.')
            self.best_return= avg_return
            self.save_checkpoint(self.best_file)

        self.history['eval_returns'].append(avg_return)
        self.history['eval_episodes'].append(self.episode)


    def train(self, num_episodes, print_interval, save_interval, eval_interval):
        '''
        Train the model for the requested number of episodes.
        '''

        avg_return, avg_length= 0.0, 0
        for i in range(num_episodes):

            ep_return, ep_length= self.simulate_episode(learn=True)
            avg_return += ep_return
            avg_length += ep_length
            self.history['episode_returns'].append(ep_return)
            self.history['episode_lengths'].append(ep_length)

            if (i+1) % print_interval == 0:
                print(f'episode {self.episode:<6}: avg score {avg_return / print_interval:0.5f}, avg len {avg_length / print_interval : <3} steps.')
                avg_return, avg_length= 0.0, 0

            if self.episode % eval_interval == 0:
                self.evaluate_model()

            if i % save_interval == 0 or i == num_episodes - 1:
                print(f'Episode {self.episode:<6}, saving checkpoint to {self.ckpt_file}')
                self.save_checkpoint(self.ckpt_file)

            self.episode += 1