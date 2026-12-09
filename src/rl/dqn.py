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




Transition= namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'terminated'))


class ReplayMemory():
    def __init__(self, capacity):
        self.memory= deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size, rng):
        return rng.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class DQN(nn.Module):
    def __init__(self, n_observations, n_actions, hidden_size, depth):
        layers= []
        layers += [nn.Linear(n_observations, hidden_size), nn.ReLU()]
        for _ in range(depth):
            layers += [nn.Linear(hidden_size, hidden_size), nn.Relu()]
        layers += [nn.Linear(hidden_size, n_actions)]
        self.network= nn.Sequential(*layers)
        self.n_actions= n_actions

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
        'replay_memory' : replay_memory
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
    s, a, r, s2, term= zip(*memory.sample(cfg.train.batch_size))
    # these are currently lists, turn them into tensors
    s= torch.stack(s)
    s2= torch.stack(s2)
    a= torch.stack(a, dtype=torch.long, device=device)
    r= torch.stack(r, dtype=torch.float32, device=device)
    term= torch.stack(term, dtype=torch.float32, device=device)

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
def train(*,policy_net : DQN, target_net : DQN, opt, run_name, ckpt_file, num_episodes, cfg : Config, device, env):
    '''
    Train the model for num_batches steps, 
    '''
    history= dict(epsisode=[], loss=[], lr=[], episode_durations=[])
    start_episode= 0
    steps_done= 0
    memory= ReplayMemory(cfg.train.replay_memory_length)

    ### load previous checkpoint, if it exists ###

    if ckpt_file.exists():
        ckpt= torch.load(ckpt_file, map_location=device)
        assert run_name == ckpt['run_name'], f'Checkpoint is for run "{ckpt["run_name"]}", not "{run_name}"!'

        cfg= Config.from_dict(ckpt['config'])
        policy_net.load_state_dict(ckpt['policy_net'])
        target_net.load_state_dict(ckpt['target_net'])
        opt.load_state_dict(ckpt['optimizer'])
        start_episode= ckpt['episode'] + 1
        steps_done= ckpt['steps_done']
        history= ckpt['history']





    ### Actual training loop ###

    policy_net.train()


    for episode in range(start_episode, start_episode + num_episodes):
        obs, _ = env.reset() # this depends on the API of env, will probably copy Gym on mine
        state= torch.tensor(obs, dtype=torch.float32, device=device)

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

            # update our memory
            next_state= torch.tensor(obs, dtype=torch.float32, device=device)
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
                history['episode_durations'].append(t+1)
                break