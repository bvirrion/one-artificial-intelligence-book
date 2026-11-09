import math
from dataclasses import dataclass

import numpy as np
from lab.runplan import finish_time, plan


@dataclass(frozen=True)
class Shape:  # the published shape of the 405B model (Llama 3 Herd, 2024); our counting rules, not theirs
    d: int = 16384
    heads: int = 128
    blocks: int = 126
    block_size: int = 8192
    batch: int = 2048  # 16M tokens an update, the last of the published batch sizes
    vocab_size: int = 128_000


PUBLISHED = {"tokens": 15.6e12, "parameters": 405e9, "gpus": 16384, "tflops": 400.0,  # per GPU, BF16, Table 4
             "unplanned": 419, "planned": 47, "days": 54}  # interruptions in a 54-day period
ASSUMED = {"save": 60.0, "restart": 600.0, "rate_sd": 0.02}  # seconds, seconds, share: not published


def sheet(tflops=PUBLISHED["tflops"], mtbf_scale=1.0, save=ASSUMED["save"], restart=ASSUMED["restart"],
          rate_sd=ASSUMED["rate_sd"]):
    p = PUBLISHED
    rate = p["gpus"] * tflops * 1e12 / (6 * p["parameters"])  # tokens a second
    mtbf = mtbf_scale * p["days"] * 24 * p["gpus"] / p["unplanned"]  # hours, one GPU
    days = p["tokens"] / rate / 86400
    young = math.sqrt(2 * save * mtbf / p["gpus"] * 3600)
    return plan(Shape(), p["tokens"], rate, machines=p["gpus"], mtbf_hours=mtbf, ckpt_seconds=save,
                restart_seconds=restart, interval=young, rate_sd=rate_sd,
                fixed={"maintenance": p["planned"] / p["days"] * days * restart})


base = sheet()
print(f"parameters {base.parameters / 1e9:.0f}B by our rules; 6PD {6 * 405e9 * 15.6e12:.2e} FLOPs; "
      f"state at 16 bytes a parameter {16 * 405e9 / 1e12:.1f} TB, {16 * 405e9 / 80e9:.0f} GPUs of 80 GB")
print(f"the job fails every {base.mtbf_hours / base.machines:.2f} hours; save every {base.interval / 60:.0f} min")
print("\n".join(f"{k:16s}{v / 86400:8.2f} days" for k, v in base.lines.items()))
days = finish_time(base, n=2000) / 86400
print(f"P50 {np.median(days):.2f}, P90 {np.quantile(days, 0.9):.2f} days; "
      f"updates over wall time {base.lines['updates'] / 86400 / np.median(days):.1%}")
print(f"{'assumption':24s}{'low':>8s}{'P90':>8s}{'high':>8s}{'P90':>8s}")
for name, key, low, high in (("TFLOP/s a GPU", "tflops", 380.0, 430.0), ("MTBF, times", "mtbf_scale", 0.5, 2.0),
                             ("save, s", "save", 10.0, 300.0), ("restart, s", "restart", 180.0, 1800.0),
                             ("rate spread", "rate_sd", 0.0, 0.05)):
    p90 = [np.quantile(finish_time(sheet(**{key: v}), n=2000) / 86400, 0.9) for v in (low, high)]
    print(f"{name:24s}{low:8g}{p90[0]:8.2f}{high:8g}{p90[1]:8.2f}")
