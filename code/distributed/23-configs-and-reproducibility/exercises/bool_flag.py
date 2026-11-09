"""Exercise 1: a boolean on the command line. Which spellings does the strict loader accept?"""
import dataclasses

from lab.configs import ConfigError, load_config


@dataclasses.dataclass(frozen=True)
class Config:
    shuffle: bool = True
    lr: float = 3e-3


for line in (["shuffle=false"], ["shuffle=False"], ["shuffle=0"], ["shuffle=no"], ["lr=true"]):
    try:
        print(f"{line[0]:14s} -> {load_config(Config, line)}")
    except ConfigError as error:
        print(f"{line[0]:14s} -> ConfigError: {error}")
