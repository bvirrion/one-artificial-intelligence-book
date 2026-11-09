"""Exercise 8: the selective model on the copy task with four times the steps, 2,400, at 2, 4
and 8 places back. Cached; about five minutes cold."""
import json
import sys
from pathlib import Path

from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from copy_mixers import CH16, accuracy, table  # noqa: E402

BACK, STEPS = (2, 4, 8), 2400


def slow():
    key = fingerprint(HERE / "slow_copy.py", HERE / "copy_mixers.py", HERE / "alt.py", HERE / "mixers.py",
                      CH16 / "copy_task.py")
    stem = f"lm17-slow-copy-{key}"
    cache = cached_run(stem, [sys.executable, str(HERE / "slow_copy.py"), stem], outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__" and len(sys.argv) > 1:
    from lab.runcache import atomic_json, cache_dir

    atomic_json({b: accuracy("selective", b + 1, steps=STEPS) for b in BACK}, cache_dir() / f"{sys.argv[1]}.json")
elif __name__ == "__main__":
    fast, long = table()["selective"], slow()
    print("places back       " + "".join(f"{b:7d}" for b in BACK))
    print("600 steps         " + "".join(f"{fast[str(b)]:7.2f}" for b in BACK))
    print(f"{STEPS:,} steps       " + "".join(f"{long[str(b)]:7.2f}" for b in BACK))
