"""Consistency training for 12,000 steps instead of 3,000, otherwise the same."""
from pathlib import Path

import _path  # noqa: F401
import torch
from s01_one_step import quality
from s08_cd import consistency, sample
from s09_ct import on_path

if __name__ == "__main__":
    model = consistency("ct-long", Path(__file__), on_path, steps=12000)
    noise = torch.randn(20000, 2, generator=torch.Generator().manual_seed(1))
    for steps in (1, 2):
        print(f"12,000 steps, {steps} step(s): {quality(sample(model, noise, steps))}")
