import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from variants import run  # noqa: E402

runs = [run("gpt", seed) for seed in (1, 2, 3)]
for r in runs:
    print(f"lab GPT, seed {r['seed']}: val {r['val']:.4f}  {r['parameters']:,} parameters  digest {r['digest']}")
vals = [r["val"] for r in runs]
print(f"mean {statistics.mean(vals):.4f}, standard deviation {statistics.stdev(vals):.4f}, "
      f"range {max(vals) - min(vals):.4f}")
