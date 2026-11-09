"""Checkpoints of a single-process run (Book 6 ch. 13): the complete training state, saved atomically, and the restart
test that proves a resume is exact.

A run's state is its weights, its optimiser's state, the number of the next update, the state of whatever chooses its
data (a ShardStream, which has state() and load_state(), or a torch.Generator), and the configuration it was built
from. save() writes all of it through lab.runcache.atomic_save, so a reader sees a whole checkpoint or the previous one.
load() refuses a checkpoint written under another configuration, and names the settings that differ. Book 8 ch. 12
shards the same contents over many workers.
"""
from dataclasses import dataclass, field
from pathlib import Path

import torch

from lab.ddp import digest
from lab.runcache import atomic_save, fingerprint


@dataclass
class TrainState:
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    data: object  # a ShardStream, or a torch.Generator
    step: int = 0
    config: dict = field(default_factory=dict)


def config_hash(config: dict) -> str:
    """Twelve hex digits over the configuration's items, in key order."""
    return fingerprint(sorted(config.items()))


def _data_state(data):
    return data.get_state() if isinstance(data, torch.Generator) else data.state()


def save(path: Path, state: TrainState) -> None:
    """Write the complete training state to path, atomically."""
    atomic_save({"model": state.model.state_dict(), "optimizer": state.optimizer.state_dict(),
                 "data": _data_state(state.data), "step": state.step, "config": state.config,
                 "config_hash": config_hash(state.config)}, Path(path))


def load(path: Path, state: TrainState) -> TrainState:
    """Restore a checkpoint into state's model, optimiser and data source, which a new process has built from
    state.config; set state.step. Raises ValueError, naming each setting that differs, if the checkpoint was written
    under another configuration."""
    saved = torch.load(Path(path))
    if saved["config_hash"] != config_hash(state.config):
        keys = sorted(set(saved["config"]) | set(state.config))
        diff = [f"{k}: {saved['config'].get(k)!r} -> {state.config.get(k)!r}" for k in keys
                if saved["config"].get(k) != state.config.get(k)]
        raise ValueError("checkpoint written under another configuration: " + "; ".join(diff))
    state.model.load_state_dict(saved["model"])
    state.optimizer.load_state_dict(saved["optimizer"])
    if isinstance(state.data, torch.Generator):
        state.data.set_state(saved["data"])
    else:
        state.data.load_state(saved["data"])
    state.step = saved["step"]
    return state


def restart_test(run_fn, stop_step: int) -> bool:
    """True when run_fn(stop=stop_step), which saves after update stop_step and resumes in a new state, ends with
    exactly the weights of run_fn(stop=None), the run without a stop: the same fingerprint."""
    return digest(run_fn(stop=None)) == digest(run_fn(stop=stop_step))
