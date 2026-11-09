"""Exercise 6: the same five seeds at two widths. For each seed, the test error at the
width given second minus the one given first, and their mean and standard deviation."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s03_network import run  # noqa: E402

for low, high in ((40, 50), (50, 100), (100, 400)):
    gaps = [run(high, kind="mse", seed=s)[6_000]["test_error"] - run(low, kind="mse", seed=s)[6_000]["test_error"]
            for s in range(5)]
    mean, sd = statistics.mean(gaps), statistics.stdev(gaps)
    print(f"width {high} minus width {low}: " + " ".join(f"{g:+.3f}" for g in gaps)
          + f"   mean {mean:+.4f}, sd {sd:.4f}, mean / (sd / sqrt 5) {mean / (sd / 5**0.5):+.2f}")
