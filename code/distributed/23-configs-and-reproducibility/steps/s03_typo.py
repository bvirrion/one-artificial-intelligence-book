"""A new file: the loader many projects write, which keeps the keys it knows so that old and new files both load,
meets a typo; then the strict loader of lab.configs, and an old file it refuses."""
import dataclasses
import json
import tempfile
from pathlib import Path

from lab.configs import ConfigError, load_config
from tiny import TrainConfig, run_child


def tolerant(cls, path):
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in json.loads(Path(path).read_text()).items() if k in known})


with tempfile.TemporaryDirectory() as root:
    experiment = Path(root) / "experiment.json"
    experiment.write_text(json.dumps({"lr_rate": 0.01}))
    config = tolerant(TrainConfig, experiment)
    print(f"tolerant loader: lr = {config.lr}; val {run_child(config).val:.3f}")
    print(f"what was meant:  lr = 0.01;  val {run_child(TrainConfig(lr=0.01)).val:.3f}")
    try:
        load_config(TrainConfig, experiment)
    except ConfigError as error:
        print("ConfigError:", error)

    old = Path(root) / "last_year.json"
    old.write_text(json.dumps({"learning_rate": 0.01, "batch_size": 64}))
    try:
        load_config(TrainConfig, old)
    except ConfigError as error:
        print("ConfigError:", error)
    RENAMED = {"learning_rate": "lr", "batch_size": "batch"}  # the migration: one line per renamed key
    migrated = {RENAMED.get(k, k): v for k, v in json.loads(old.read_text()).items()}
    print("migrated:", load_config(TrainConfig, ("last_year.json, migrated", migrated)))
