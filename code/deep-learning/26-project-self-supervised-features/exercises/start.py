"""Exercise 7: is the contrastive encoder a better start than a random one, seed by seed?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_design import COUNTS  # noqa: E402
from s09_curve import tables  # noqa: E402

if __name__ == "__main__":
    t = tables()
    tuned, scratch = t["contrastive, fine-tuned"], t["supervised from scratch"]
    print("labels   fine-tuned minus scratch, per seed     mean   seeds ahead")
    for n in COUNTS:
        gaps = [a - b for a, b in zip(tuned[n], scratch[n], strict=True)]
        print(f"{n:6d}   " + "  ".join(f"{g:+.3f}" for g in gaps)
              + f"   {sum(gaps) / 3:+.3f}   {sum(g > 0 for g in gaps)} of 3")
