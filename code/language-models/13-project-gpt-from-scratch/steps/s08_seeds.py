import json
import statistics
import sys
from pathlib import Path

from lab.base_model import base_report
from lab.runcache import ROOT, cached_run, fingerprint

script = Path(__file__).resolve().parents[1] / "exercises" / "small_seed.py"
lab = ROOT / "code" / "lab"
key = fingerprint(script, *(lab / name for name in ("gpt.py", "base_model.py", "corpus.py", "schedules.py")))
runs = []
for seed in range(1, 6):
    stem = f"lm13-small-seed{seed}-{key}"
    cache = cached_run(stem, [sys.executable, str(script), str(seed), stem], outputs=(".json",))
    runs.append(json.loads((cache / f"{stem}.json").read_text(encoding="utf8")))
for run in runs:
    print(f"seed {run['seed']}: val {run['val']:.4f}  digest {run['digest']}")
print(f"the cached small run: val {base_report('small')['val']:.4f}  digest {base_report('small')['digest']}")
vals = [run["val"] for run in runs]
print(f"mean {statistics.mean(vals):.4f}  standard deviation {statistics.stdev(vals):.4f}  "
      f"range {max(vals) - min(vals):.4f}")
