"""Predictions on the development set with first guesses for the two free parameters, half
the peak and half the overlap: each point's predicted throughput, its parts, its error."""
from points import dev
from throughput import parts, predict

f, o = 0.5, 0.5
print(f"f {f}, o {o}: seconds of an iteration (compute, tensor-parallel, data-parallel)")
for x in dev:
    compute, tp, dp = parts(x, f)
    print(f"  {x.name:5} {compute:6.2f} {tp:5.2f} {dp:5.2f} | predicted {predict(x, f, o):5.1f}"
          f" published {x.X:3.0f}: {predict(x, f, o) / x.X - 1:+6.1%}")
