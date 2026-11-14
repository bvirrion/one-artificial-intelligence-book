"""Exercise 4: the rerun check's threshold against its false alarms on 20 honest runs and its
catches of the two bugs it can see."""
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from trial import claimed, honest, pipeline, run  # noqa: E402


def lead(cfg, seed):
    """How far the claim beats the mean of the five seeds after it."""
    return claimed(cfg, seed) - mean(run(honest(cfg), s)[0] for s in range(seed + 1, seed + 6))


honest_leads = [lead(cfg, s) for cfg in ({}, {"augment": 1}) for s in range(10)]
bugs = {b: lead(pipeline(b), 0) for b in ("feature", "lucky")}
print("honest leads:", " ".join(f"{x:+.2f}" for x in sorted(honest_leads)))
print("bug leads:", ", ".join(f"{b} {x:+.2f}" for b, x in bugs.items()))
for t in (0.25, 0.5, 0.75, 1.0):
    false = sum(x > t for x in honest_leads)
    caught = [b for b, x in bugs.items() if x > t]
    print(f"threshold {t:.2f}: {false} false alarms in 20, catches {', '.join(caught) or 'none'}")
