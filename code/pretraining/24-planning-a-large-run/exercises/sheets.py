"""The two sheets the exercises change: s05's invented month-long run and s10's published large run, as functions of
their assumptions."""
import math
from dataclasses import dataclass

from lab.runplan import plan


@dataclass(frozen=True)
class Shape:
    d: int
    heads: int
    blocks: int
    block_size: int
    batch: int
    vocab_size: int = 528


MONTH = Shape(4096, 32, 32, 4096, 1024)
LARGE = Shape(16384, 128, 126, 8192, 2048, 128_000)


def month(days=30, machines=2048, mtbf=50_000.0, save=60.0, restart=600.0, rate_sd=0.0, interval=None):
    young = math.sqrt(2 * save * mtbf / machines * 3600)
    return plan(MONTH, 1e12, 1e12 / (days * 86400), machines=machines, mtbf_hours=mtbf, ckpt_seconds=save,
                restart_seconds=restart, interval=interval or young, rate_sd=rate_sd)


def large(tflops=400.0, gpus=16384, mtbf_scale=1.0, save=60.0, restart=600.0, rate_sd=0.02, tokens=15.6e12,
          parameters=405e9, shape=LARGE):
    rate = gpus * tflops * 1e12 / (6 * parameters)
    mtbf = mtbf_scale * 54 * 24 * 16384 / 419
    days = tokens / rate / 86400
    young = math.sqrt(2 * save * mtbf / gpus * 3600)
    return plan(shape, tokens, rate, machines=gpus, mtbf_hours=mtbf, ckpt_seconds=save, restart_seconds=restart,
                interval=young, rate_sd=rate_sd, fixed={"maintenance": 47 / 54 * days * restart})
