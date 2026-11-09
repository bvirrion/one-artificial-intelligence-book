"""Exercise 2: one learning rate, five spellings. Which configs have the same hash?"""
import dataclasses

from lab.configs import canonical, config_hash, load_config


@dataclasses.dataclass(frozen=True)
class Config:
    lr: float = 3e-3


for label, lr in [("0.01", 0.01), ("1e-2", 1e-2), ("0.010", 0.010), ("1 / 100", 1 / 100), ("0.1 * 0.1", 0.1 * 0.1),
                  ("int 1", 1), ("float 1.0", 1.0)]:
    config = load_config(Config, {"lr": lr})
    print(f"{label:10s} {canonical(config):28s} {config_hash(config)}")
