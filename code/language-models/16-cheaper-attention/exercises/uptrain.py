"""Exercise 7: uptraining. Train four-head attention, mean-pool its key and value heads into one, and continue for
75 or 300 steps (5 and 20 per cent of 1,500); a copy of the four-head model continues the same way as a control.
Cached; about 75 s a seed cold."""
import inspect
import json
import sys
from pathlib import Path

from lab import modern
from lab.runcache import cached_run, fingerprint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attn  # noqa: E402

HERE = Path(__file__).resolve().parent
EXTRA, UP_LR, UP_WARMUP = (75, 300), 5e-4, 10


def uptrain(seed=1):
    key = fingerprint(HERE / "uptrain.py", HERE / "uptrain_run.py", HERE / "attn.py",
                      inspect.getsource(modern.GroupedAttention), inspect.getsource(modern.band_mask))
    stem = f"lm16-uptrain-seed{seed}-{key}"
    command = [sys.executable, str(HERE / "uptrain_run.py"), str(seed), stem]
    cache = cached_run(stem, command, outputs=(".json",))
    return json.loads((cache / f"{stem}.json").read_text(encoding="utf8"))


if __name__ == "__main__":
    print("seed  4 heads  pooled, no training  pooled +75  pooled +300  4 heads +75  4 heads +300  1 group, scratch")
    for seed in (1, 2):
        r = uptrain(seed)
        scratch = attn.run(seed, groups=1)["val"]
        print(f"{seed:4d} {r['mha']:8.3f} {r['pooled']:20.3f} {r['pooled+75']:11.3f} {r['pooled+300']:12.3f}"
              f" {r['mha+75']:12.3f} {r['mha+300']:13.3f} {scratch:16.3f}")
