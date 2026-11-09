"""The chapter's small runs, its target and the big run's result, for the exercises."""
import json

from lab.runcache import cache_dir
from lab.scaling import GridPoint, size_of, small_pool

TARGET = GridPoint.tier("G5", 2**22)
AT = (size_of(TARGET), TARGET.tokens)
ROWS = small_pool(size_of(GridPoint.tier("G4", 2**20)), 2**20)


def actual() -> float:
    return json.loads((cache_dir() / "pretraining-26" / "big" / "result.json").read_text(encoding="utf8"))["held_out"]
