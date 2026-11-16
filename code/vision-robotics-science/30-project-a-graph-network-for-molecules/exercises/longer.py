"""Exercise 7: is the network with distances short of training? Seed 0 of both networks on the
scaffold split, trained three times longer (18,000 steps; cached, about 3 and 6 minutes)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import runs  # noqa: E402

for name, change in (("graph", {}), ("graph with distances", {"geo": True})):
    short = runs.network("scaffold", 0, **change)
    long = runs.network("scaffold", 0, steps=18000, **change)
    print(f"{name:20s}: 6,000 steps {runs.errors(short, 'scaffold').mean():.3f} eV, "
          f"18,000 steps {runs.errors(long, 'scaffold').mean():.3f} eV; best validation at "
          f"step {500 * (1 + min(range(len(long['curve'])), key=long['curve'].__getitem__)):,}")
