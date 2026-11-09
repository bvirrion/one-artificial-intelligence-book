import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from grid import run  # noqa: E402

print("vocabulary  characters per token  nats per token  bits per character, seeds 1 to 3   mean")
for vocab in (512, 1024, 2048):
    runs = [run(seed, vocab=vocab) for seed in (1, 2, 3)]
    per_char = [r["val"] * r["val_tokens"] / r["val_chars"] / math.log(2) for r in runs]
    print(f"{vocab:10d} {runs[0]['val_chars'] / runs[0]['val_tokens']:21.3f} "
          f"{statistics.mean(r['val'] for r in runs):15.3f}   " + "  ".join(f"{b:.4f}" for b in per_char)
          + f"          {statistics.mean(per_char):.4f}")
