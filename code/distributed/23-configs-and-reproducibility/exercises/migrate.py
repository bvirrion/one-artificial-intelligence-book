"""Exercise 6: configs that carry a version, and a chain of migrations from each version to the next."""
import dataclasses

from lab.configs import ConfigError, load_config


@dataclasses.dataclass(frozen=True)
class Config:
    lr: float = 3e-3
    batch: int = 32
    d: int = 32


def v1_to_v2(c):
    return {"lr": c["learning_rate"], "batch": c["batch_size"], **({"width": c["width"]} if "width" in c else {})}


def v2_to_v3(c):
    return {("d" if k == "width" else k): v for k, v in c.items()}


MIGRATIONS = {1: v1_to_v2, 2: v2_to_v3}
CURRENT = 3


def load(raw):
    version = raw.get("version")
    if not isinstance(version, int) or not 1 <= version <= CURRENT:
        raise ConfigError(f"version {version!r}: this code reads versions 1 to {CURRENT}")
    c = {k: v for k, v in raw.items() if k != "version"}
    for v in range(version, CURRENT):
        c = MIGRATIONS[v](c)
    return load_config(Config, (f"version {version}", c))


for raw in ({"version": 1, "learning_rate": 0.01, "batch_size": 64, "width": 48}, {"version": 2, "lr": 0.01,
            "batch": 64, "width": 48}, {"version": 3, "lr": 0.01, "batch": 64, "d": 48}, {"version": 4, "lr": 0.01},
            {"lr": 0.01}):
    try:
        print(load(raw))
    except ConfigError as error:
        print("ConfigError:", error)
