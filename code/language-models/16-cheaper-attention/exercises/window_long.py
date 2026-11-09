"""Exercise 6: does a window of 4 still beat full attention when training is four times longer? One seed each, cached;
about 7 minutes cold."""
import inspect
import json
import sys
from pathlib import Path

from lab import modern
from lab.runcache import cached_run, fingerprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn  # noqa: E402

HERE = Path(__file__).resolve().parent


def run_long(window, seed=1):
    key = fingerprint(HERE / "window_long.py", HERE / "window_long_run.py", HERE / "attn.py",
                      inspect.getsource(modern.GroupedAttention), inspect.getsource(modern.band_mask))
    stem = f"lm16-long-w{window}-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "window_long_run.py"), str(window), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    print("window   val at 1,500 steps (seed 1)   val at 6,000 steps (seed 1)")
    for window in (4, None):
        short = attn.run(1, groups=4, window=window)["val"]
        print(f"{window or 'full':>6} {short:29.3f} {run_long(window)['val']:29.3f}")
