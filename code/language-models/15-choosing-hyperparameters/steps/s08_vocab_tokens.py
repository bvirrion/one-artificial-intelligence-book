import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from grid import STEPS, run  # noqa: E402

print("vocabulary  all parameters  val tokens   nats per token, seeds 1 to 3   mean   laptop ms per step")
for vocab in (512, 1024, 2048):
    runs = [run(seed, vocab=vocab) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    ms = statistics.median(1000 * r["seconds"] / STEPS for r in runs)
    print(f"{vocab:10d} {runs[0]['parameters']:15,} {runs[0]['val_tokens']:11,}   "
          + "  ".join(f"{v:.3f}" for v in vals) + f"          {statistics.mean(vals):.3f} {ms:12.1f}")
