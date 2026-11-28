"""Exercise 28.8: MT-NLG's batch of 1,920 spread over more and more GPUs: the model's seconds
an iteration and throughput a GPU from 1,120 to 6,720 GPUs (d from 4 to 24). A model."""
import common  # noqa: F401
from acceptance import fit
from points import Point, dev
from throughput import parts, predict

f, o = fit(dev)
for d in (4, 6, 8, 12, 16, 24):
    x = Point("MT-NLG", "F2", "A100", 105, 20480, 51200, 2048, 1920, 8, 35, 280 * d, 0, True)
    seconds = sum(parts(x, f))
    print(f"{x.n:5,} GPUs: {seconds:5.1f} s an iteration, {predict(x, f, o):5.1f} TFLOP/s, "
          f"bubble {34 / (1920 // d):.0%}")
