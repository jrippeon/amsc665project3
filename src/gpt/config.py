from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    vocab_size: int
    n_layers: int = 6
    n_embed: int = 384
    block_size: int = 256 # context window
    n_heads: int = 6
    dropout: float = 0.2
    bias: bool = False

@dataclass
class TrainConfig:
    lr: float = 3e-4
    batch_size: int = 64
    max_iters: int = 500
    seed: int = 1234
    gamma: float = 1

@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def from_dict(d):
        return Config(
            model=ModelConfig(**d['model']),
            train=TrainConfig(**d['train'])
        )