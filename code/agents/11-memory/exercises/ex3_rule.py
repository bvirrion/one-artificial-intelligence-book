"""Exercise 3: which passing mentions the write policy keeps, by sentence."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import re  # noqa: E402
from collections import Counter  # noqa: E402

from lab.memory import PASSING, StandInExtractor, keep  # noqa: E402
from year import TURNS  # noqa: E402

extractor, kept, saved = StandInExtractor(), Counter(), Counter()
for turns in TURNS.values():
    for t in turns:
        p = extractor.propose(t)
        if p and t.kind == "passing":
            shape = next(s for ss in PASSING.values() for s in ss
                         if re.fullmatch(re.escape(s).replace(r"\{v\}", ".+"), t.text))
            saved[shape] += 1
            kept[shape] += keep(*p)
for shape in saved:
    print(f"{shape:40} saved {saved[shape]:3}  kept {kept[shape]:3}")
print(f"kept {sum(kept.values())} of {sum(saved.values())}")
