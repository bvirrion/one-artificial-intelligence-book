"""Exercise 5: the share of output tokens computed for nobody when a share of users leave at a uniform point of their
answer, by the chart's simulation and by the formula; and with a cancellation that lags by 1, 5 and 20 tokens."""
import runpy
from pathlib import Path

fig = runpy.run_path(str(Path(__file__).parents[1] / "figures" / "fig_streaming.py"))
for share in (0.1, 0.3):
    none, _ = fig["waste"](share)
    lags = ", ".join(f"lag {lag:2}: {100 * fig['waste'](share, lag)[1]:5.2f} %" for lag in (1, 5, 20))
    print(f"{share:.0%} leave: simulated {100 * none:5.2f} %, formula {100 * share / 2:5.2f} %; {lags}")
