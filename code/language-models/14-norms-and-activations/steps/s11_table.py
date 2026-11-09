import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from variants import VARIANTS, run  # noqa: E402

base = [run("gpt", seed)["val"] for seed in (1, 2, 3)]
floor = max(base) - min(base)
print(f"floor: the lab GPT's range over three seeds, {floor:.4f}")
print("variant       mean val    range     gain   gain/floor  parameters  laptop ms per step")
for variant in VARIANTS:
    runs = [run(variant, seed) for seed in (1, 2, 3)]
    vals = [r["val"] for r in runs]
    gain = statistics.mean(base) - statistics.mean(vals)
    ms = statistics.median(1000 * r["seconds"] / 5000 for r in runs)
    print(f"{variant:12s} {statistics.mean(vals):9.4f} {max(vals) - min(vals):8.4f} {gain:+8.4f} {gain / floor:+11.1f} "
          f"{runs[0]['parameters']:11,} {ms:12.1f}")
