"""Exercise 7: set the log-probability threshold on a calibration week of n requests, the
cheapest that keeps within one point of ASSISTANT there; check it on a new week of 3,000."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cascade import answers, cascade, single  # noqa: E402
from traffic import traffic  # noqa: E402

GRID = (-0.1, -0.25, -0.5, -0.75, -1.0, -1.5, -2.0, -3.0)
test = traffic(3000, seed=9)
test_ans = answers(test)
alone = single(test, test_ans[1])[0]
for n in (100, 300, 1000, 3000):
    picks = []
    for seed in range(10, 20):
        cal = traffic(n, seed=seed)
        ans = answers(cal)
        target = single(cal, ans[1])[0] - 0.01
        fits = [t for t in GRID if cascade(cal, *ans, lambda a: a["logprob"], t)[0] >= target]
        picks.append(min(fits, key=lambda t: cascade(cal, *ans, lambda a: a["logprob"], t)[1]))
    losses = [alone - cascade(test, *test_ans, lambda a: a["logprob"], t)[0] for t in picks]
    print(f"calibrated on {n:4} requests, ten times: thresholds {sorted(set(picks))}")
    print(f"  on the new week: worst loss {max(losses):.3f}; over one point in"
          f" {sum(x > 0.01 for x in losses)} of 10")
