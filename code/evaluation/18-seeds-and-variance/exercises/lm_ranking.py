"""Exercise 8: Book 9 compared fine-tunes with three seeds each. With the seed sd measured on
ten seeds, how often do medians of three seeds rank two recipes right when the true gap is
0.02, 0.04 or 0.06? Normal draws with the measured sd."""
import random
import sys
from pathlib import Path
from statistics import median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.sft import cached  # noqa: E402

sd = stdev(cached("lab.sft:sft_trial", start="small", n=3000, seed=s)["new_words"]["score"]
           for s in range(1, 11))
rng = random.Random(0)
print(f"seed sd {sd:.3f}")
for gap in (0.02, 0.04, 0.06):
    for k in (1, 3, 10):
        right = sum(median(rng.gauss(gap, sd) for _ in range(k))
                    > median(rng.gauss(0, sd) for _ in range(k)) for _ in range(4000))
        print(f"gap {gap:.2f}, {k:>2} seeds each: right {right / 4000:.2f}")
