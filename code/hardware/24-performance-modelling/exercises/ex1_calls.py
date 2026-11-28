"""Exercise 24.1: how much of each predicted step the cost per call makes, for the tiny model,
SMALL and BASE, with the laptop s04 fitted. A model: nothing is timed."""
import common  # noqa: F401
from fitted import fitted
from lab.base_model import BASE, SMALL, TINY
from lab.perfmodel import calls, gpt_ops

hw = fitted()
for name, cfg, B in (("TINY", TINY, 8), ("SMALL", SMALL, 16), ("BASE", BASE, 8)):
    ops = gpt_ops(cfg, B, cfg.block_size)
    step, fixed = hw.compute_time(ops), calls(ops) * hw.op_overhead
    print(f"{name:5} B {B:2} T {cfg.block_size:3}: {calls(ops):3} calls, step {step * 1e3:6.2f} ms, "
          f"calls {fixed * 1e3:5.2f} ms = {fixed / step:5.1%}")
