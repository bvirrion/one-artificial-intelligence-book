"""Writes figdata/hardware/27-cost-per-run-and-per-token/batch.csv: dollars per million decode
tokens against batch on each part at context 128, from the chapter's serving model."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from serving import per_million  # noqa: E402

OUT = HERE.parents[2] / "figdata/hardware/27-cost-per-run-and-per-token"
OUT.mkdir(parents=True, exist_ok=True)
batches = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
rows = [f"{b},{per_million('H100', b, 128):.4f},{per_million('A100', b, 128):.4f}" for b in batches]
(OUT / "batch.csv").write_text("batch,h100,a100\n" + "\n".join(rows) + "\n", encoding="utf8")
print(f"{len(rows)} batches written")
