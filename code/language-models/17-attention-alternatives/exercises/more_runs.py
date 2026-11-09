"""Exercise 5: attention trained for about the seconds the selective model's 1,500 steps took
(7,500 steps, one seed). Cached; about four minutes cold."""
import json
import sys
from pathlib import Path

from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import alt  # noqa: E402

LONG_STEPS = 7500


def run_long(seed=1):
    key = fingerprint(HERE / "more_runs.py", HERE / "more_runs_run.py", HERE / "alt.py",
                      HERE / "mixers.py")
    stem = f"lm17-long-attention-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "more_runs_run.py"), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    att, sel, long = alt.run(1, "attention"), alt.run(1, "selective"), run_long()
    print(f"selective, {alt.STEPS:,} steps: val {sel['val']:.3f} in {sel['seconds']:.0f} s")
    print(f"attention, {alt.STEPS:,} steps: val {att['val']:.3f} in {att['seconds']:.0f} s")
    print(f"attention, {LONG_STEPS:,} steps: val {long['val']:.3f} in {long['seconds']:.0f} s")
