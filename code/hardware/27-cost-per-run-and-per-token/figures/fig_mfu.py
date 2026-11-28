"""Writes figdata/hardware/27-cost-per-run-and-per-token/mfu.csv: the rental cost of Llama 3.1
405B's pre-training on H100s against the share of peak reached, from 6 N D FLOPs."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from inputs import LLAMA, PEAK, PRICE_HOUR  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/27-cost-per-run-and-per-token"
OUT.mkdir(parents=True, exist_ok=True)
flops = 6 * LLAMA["params"] * LLAMA["tokens"]
rows = []
for k in range(20, 61, 2):
    mfu = k / 100
    rows.append(f"{mfu:.2f},{flops / (mfu * PEAK['H100']) / 3600 * PRICE_HOUR['H100'] / 1e6:.2f}")
(OUT / "mfu.csv").write_text("mfu,cost\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} points written")
