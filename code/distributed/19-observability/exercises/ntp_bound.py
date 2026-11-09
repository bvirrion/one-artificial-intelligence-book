"""Exercise 5: the offset estimate when the two directions of the link are not equally fast. The true offset is 20 ms;
the way out takes `out` ms, the way back `back` ms; the reply leaves 0.1 ms after the request arrives."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from telemetry import offset  # noqa: E402

TRUE = 20.0
for out, back in ((1.0, 1.0), (1.0, 3.0), (5.0, 1.0), (0.1, 9.9)):
    t0 = 0.0
    t1 = t0 + out + TRUE  # their clock
    t2 = t1 + 0.1
    t3 = t2 - TRUE + back
    est, bound = offset(t0, t1, t2, t3)
    print(f"out {out:4.1f} back {back:4.1f}: estimate {est:6.2f} ms, error {est - TRUE:+5.2f}, bound {bound:4.2f}")
