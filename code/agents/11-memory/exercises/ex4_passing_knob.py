"""Exercise 4: appending against superseding, under the write policy, as the extractor's
passing knob varies."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.memory import StandInExtractor  # noqa: E402
from year import replay, score  # noqa: E402

for p in (0.0, 0.1, 0.3, 0.5, 0.8):
    row = []
    for supersede in (False, True):
        g = replay(rule=True, supersede=supersede, extractor=StandInExtractor(passing=p))[1]
        fixed, moved, nf, nm = score(g)
        row.append((fixed * nf + moved * nm) / (nf + nm))
        row += [fixed, moved]
    print(f"passing {p}: append all {row[0]:.3f} ({row[1]:.3f}, {row[2]:.3f});"
          f" supersede all {row[3]:.3f} ({row[4]:.3f}, {row[5]:.3f})")
