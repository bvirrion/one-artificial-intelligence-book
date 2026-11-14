"""Exercise 5: how many items a prompt comparison needs, from the paired differences of s04."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from statistics import stdev

from lab.evalstats import items_for_power, mde

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s04 = runpy.run_path(str(HERE / "steps" / "s04_paired.py"), run_name="exercise")

if __name__ == "__main__":
    d = [y - x for x, y in zip(s04["a"], s04["b"], strict=True)]
    sd_paired = stdev(d)
    p = sum(s04["a"]) / len(d)
    sd_unpaired = (2 * p * (1 - p)) ** 0.5  # two independent 0/1 scores
    print(f"sd of a paired difference {sd_paired:.3f}; of an unpaired one about {sd_unpaired:.3f}")
    for delta in (0.05, 0.02, 0.01):
        print(f"to detect {delta:.2f} at 80% power: paired {items_for_power(sd_paired, delta)} items,"
              f" unpaired {items_for_power(sd_unpaired, delta)} per prompt")
    print(f"smallest difference 480 paired items detect: {mde(sd_paired, 480):.3f}")
