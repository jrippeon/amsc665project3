import torch
import torch.nn as nn
from collections import namedtuple, deque
from dataclasses import asdict
import os
from config import Config
import random




Transition= namedtuple('Transition', ('state', 'action', 'next_state', 'reward'))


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
            return self.network(state).argmax(dim=-1)
        


def save_checkpoint(run_name, ckpt_file, policy_net, target_net, opt, episode, cfg, loss_history, replay_memory):
    ckpt={
        'run_name': run_name,
        'policy_net': policy_net.state_dict(),
        'target_net': target_net.state_dict(),
        'optimizer': opt.state_dict(),
        'episode': episode,
        'loss_history': loss_history,
        'config': asdict(cfg),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'replay_memory' : replay_memory
    }
    tmp= ckpt_file.with_suffix('.tmp')
    torch.save(ckpt, tmp)
    os.replace(tmp, ckpt_file)

#                                             I put the type hint solely so my IDE autocompletes lol
#                                                                               v
def train(*,policy_net, target_net, opt, run_name, ckpt_file, num_episodes, cfg : Config, device, env):
    '''
    Train the model for num_batches steps, 
    '''
    history= dict(epsisode=[], loss=[], lr=[])
    start_episode= 0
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
        history= ckpt['history']

    ### routine to update the model ###
    def optimize_step():

        # if we don't have enough memory steps to make up a full batch, don't even try
        # NOTE: the memory is shared ACROSS episodes, so we're not simply giving
        # up if the model consistently dies before we fill the memory in each episode
        if len(memory) < cfg.train.batch_size:
            return

        # take a random sample of memory 
        transitions= memory.sample()

        # this flips it inside out, so that each field of the Transition is an
        # array representing the whole batch 
        batch= Transition(*zip(*transitions))

        # identify all the states in our batch which are non-final
        # (if it's a final state there's not a lot we can do now is there?)
        non_final_mask= torch.tensor(
            tuple(map(lambda s : s is not None, batch.next_state)), 
            device=device, 
            dtype=torch.bool)
        non_final_next_states= torch.cat([s for s in batch.next_state if s is not None])

        # we need to glue the python arrays into torch tensors
        state_batch= torch.cat(batch.state)
        action_batch= torch.cat(batch.action)
        reward_batch= torch.cat(batch.reward)

        # policy_net computes the value of every action at the states in the batch
        # we then select only the actions we actually took with the gather
        state_action_values= policy_net(state_batch).gather(1, action_batch)

        # computing the values of the next state, with a default of zero if it's terminal
        next_state_values= torch.zeros(cfg.train.batch_size, device=device)
        with torch.no_grad(): # we don't ever differentiate the target net
            # the value of the next state is just the max over all actions we could take
            next_state_values[non_final_mask]= target_net(non_final_next_states).max(1).values

        # the action values of this state, just Bellman
        expected_state_action_values= (next_state_values * cfg.train.gamma) + reward_batch

        # the random reference I found uses Huber loss, to not be distorted by outliers
        criterion= nn.SmoothL1Loss()
        loss= criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        # now do the optimization step
        opt.zero_grad()
        loss.backward()
        # gradient clipping
        nn.utils.clip_grad_value_(policy_net.parameters(), cfg.train.clip)
        opt.step()





    ### Actual training loop ###

    policy_net.train()


    for episode in range(start_episode, start_episode + num_episodes):
        state, info= env.reset()