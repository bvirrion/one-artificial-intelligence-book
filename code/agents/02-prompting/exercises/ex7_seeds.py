"""Exercise 7: at temperature 1, how much of a score's spread is the sampling and how much the items."""
import io
import runpy
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean, stdev

from lab.evalstats import mean_ci
from lab.harness import Decoding, run

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s01 = runpy.run_path(str(HERE / "steps" / "s01_suite.py"), run_name="exercise")

if __name__ == "__main__":
    suite = s01["suite"].replace(decoding=Decoding(max_new=8, temperature=1.0))
    res = run(suite, s01["model"], seeds=range(8))
    by_seed = [mean(r["score"] for r in res.records if r["seed"] == s) for s in range(8)]
    print("score per seed:", " ".join(f"{x:.3f}" for x in by_seed))
    one = mean_ci([r["score"] for r in res.records if r["seed"] == 0])
    print(f"sd across seeds {stdev(by_seed):.4f}; standard error over the 480 items: one seed "
          f"{one.se:.4f}, the mean of eight {res.score()['all'].se:.4f}")
    per_item = res.per_item()
    print(f"mean over seeds {mean(per_item.values()):.3f}; "
          f"items right on every seed {sum(v == 1 for v in per_item.values())}, "
          f"on none {sum(v == 0 for v in per_item.values())}, of {len(per_item)}")
