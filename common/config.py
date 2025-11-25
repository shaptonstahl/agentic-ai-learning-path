from dataclasses import dataclass

@dataclass
class TrainingConfig:
    batch_size: int = 32
    lr: float = 1e-4
    epochs: int = 3
    weight_decay: float = 0.0
