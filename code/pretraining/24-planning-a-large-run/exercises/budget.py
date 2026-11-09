import numpy as np
from lab.runplan import finish_time
from sheets import Shape, large

shape = Shape(8192, 64, 80, 8192, 2048, 128_000)  # the published 70B shape, on 15T tokens
P, D, DEADLINE = 70e9, 15e12, 60.0


def p90(gpus, **change):
    drawn = finish_time(large(gpus=gpus, tokens=D, parameters=P, shape=shape, **change), n=2000)
    return np.quantile(drawn, 0.9) / 86400


print(f"6PD {6 * P * D:.2e} FLOPs; state at 16 bytes a parameter {16 * P / 1e12:.2f} TB")
gpus = next(g for g in range(2048, 8193, 256) if p90(g) <= DEADLINE)  # the fewest, in steps of 32 servers of 8
p = large(gpus=gpus, tokens=D, parameters=P, shape=shape)
print(f"{gpus} GPUs: updates {p.lines['updates'] / 86400:.2f} days, a failure every {p.mtbf_hours / gpus:.2f} h, "
      f"save every {p.interval / 60:.0f} min, P90 {p90(gpus):.2f} days, GPU-hours at P90 {gpus * p90(gpus) * 24:,.0f}")
print("\n".join(f"  {k:12s}{v / 86400:7.2f} days" for k, v in p.lines.items() if v))
for name, change in (("save 300 s", {"save": 300.0}), ("restart 30 min", {"restart": 1800.0}),
                     ("380 TFLOP/s", {"tflops": 380.0}), ("MTBF halved", {"mtbf_scale": 0.5}),
                     ("rate spread 5 %", {"rate_sd": 0.05})):
    print(f"{gpus} GPUs, {name:16s} P90 {p90(gpus, **change):6.2f} days")
