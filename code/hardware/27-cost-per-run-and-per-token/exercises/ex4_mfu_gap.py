"""Exercise 27.4: the share of peak an A100 must reach to train as cheaply per FLOP as an H100
at 0.38 to 0.43, at their rental prices."""
import common  # noqa: F401
from inputs import PEAK, PRICE_HOUR

for mfu in (0.38, 0.41, 0.43):
    need = mfu * (PRICE_HOUR["A100"] / PEAK["A100"]) / (PRICE_HOUR["H100"] / PEAK["H100"])
    print(f"H100 at {mfu:.2f}: the A100 needs {need:.2f}")
