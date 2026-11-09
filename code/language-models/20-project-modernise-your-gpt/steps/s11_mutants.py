import itertools
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import floor, null_gains, run  # noqa: E402

d = null_gains()
F = floor(d)
triples = [statistics.mean(t) for t in itertools.combinations(d, 3)]
print(f"the rule: floor {F:.4f}, false accepts {sum(m > F for m in triples)}"
      f" of {len(triples)}")

reused = floor([d[0]] * 3)  # mutant 1: seed 1's A/A result counted as three seeds
false = sum(m > reused for m in triples)
print(f"one seed reused: floor {reused:.4f}, false accepts {false} of {len(triples)}")


def subset_gain(seed, a, b):  # mutant 2: each arm scored on its own 32 random windows
    return run((), seed)["subsets"][a] - run(("redraw",), seed)["subsets"][b]


same = [subset_gain(s, 0, 0) for s in range(1, 11)]
other = [subset_gain(s, 0, 1 + s % 9) for s in range(1, 11)]
arms = (("full validation split", d), ("same 32 windows", same),
        ("different windows", other))
for label, g in arms:
    means = [statistics.mean(t) for t in itertools.combinations(g, 3)]
    print(f"{label:22s} sd of a null gain {statistics.stdev(g):.4f}   "
          f"accepted at floor {F:.4f}: {sum(m > F for m in means):3d} of {len(means)}")
