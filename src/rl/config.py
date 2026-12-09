from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    depth: int = 1
    width: int = 128
    n_observations : int
    n_actions : int

@dataclass
class TrainConfig:
    lr: float = 3e-4
    batch_size: int = 64
    # how much to discount the future
    gamma: float = 1 - 1e-2
    # soft update parameter
    tau : float = 0.005
    target_update_freq : int = 1000 # how frequently we replace the target net
    # parameter for epsilon-greedy search, with annealing at beginning
    eps_init: float = 0.9
    eps_end : float = 0.01
    eps_decay : int = 2500

    replay_memory_length : int = 10000

    # gradient clipping
    grad_clip : float = 100

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def from_dict(d):
        return Config(
            model=ModelConfig(**d['model']),
            train=TrainConfig(**d['train'])
        )