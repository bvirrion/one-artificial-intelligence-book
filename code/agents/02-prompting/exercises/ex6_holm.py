"""Exercise 6: all 15 pairs of the six example orders of s07, each tested, then Holm-corrected."""
import io
import runpy
from contextlib import redirect_stdout
from itertools import combinations
from pathlib import Path

from lab.evalstats import holm, paired_diff

HERE = Path(__file__).resolve().parents[1]
with redirect_stdout(io.StringIO()):
    s07 = runpy.run_path(str(HERE / "steps" / "s07_order.py"), run_name="exercise")

if __name__ == "__main__":
    scores = s07["scores"]
    pairs = list(combinations(scores, 2))
    ps = [paired_diff(scores[a], scores[b]).p for a, b in pairs]
    print(f"{len(pairs)} pairs; below 0.05 alone: {sum(p < 0.05 for p in ps)}; "
          f"smallest p {min(ps):.3f}; rejected after Holm: {sum(holm(ps))}")
