"""Exercise 6: a window of 4 against full attention when positions are rotary (chapter 9's Rope) instead of learned.
Three seeds each, cached; about four minutes cold."""
import inspect
import json
import sys
from pathlib import Path

from lab import modern
from lab.runcache import cached_run, fingerprint

HERE = Path(__file__).resolve().parent
CH9 = HERE.parents[1] / "09-position" / "exercises"
sys.path.insert(0, str(HERE))
import attn  # noqa: E402


def run_rope(window, seed=1):
    key = fingerprint(HERE / "rope_window.py", HERE / "rope_window_run.py", HERE / "attn.py", CH9 / "positions.py",
                      inspect.getsource(modern.band_mask))
    stem = f"lm16-rope-w{window}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "rope_window_run.py"), str(window), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    print("positions  window   val, seeds 1 to 3      mean")
    for name, runner in (("learned", lambda w, s: attn.run(s, groups=4, window=w)), ("rotary", run_rope)):
        for window in (4, None):
            vals = [runner(window, seed)["val"] for seed in (1, 2, 3)]
            print(f"{name:9s} {window or 'full':>6}   " + "  ".join(f"{v:.3f}" for v in vals)
                  + f"   {sum(vals) / 3:.3f}")
