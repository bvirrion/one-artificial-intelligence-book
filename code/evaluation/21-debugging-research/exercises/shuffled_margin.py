"""Exercise 5: the shuffled-label control on five seeds, for the honest pipeline and each bug."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from trial import BUGS, honest, pipeline, run  # noqa: E402

for bug in [None, *BUGS]:
    cfg = {**honest(pipeline(bug) if bug else pipeline()), "shuffle": 1}
    scores = [run(cfg, s)[0] for s in range(5)]
    print(f"{bug or 'honest':<8}" + "".join(f"{x:7.1f}" for x in scores)
          + f"   lowest {min(scores):.1f}, highest {max(scores):.1f}")
