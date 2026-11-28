"""Write the chart data of Book 21, chapter 23: ten recipes measured by a cheap proxy run and by the full run, from
the seeded simulation in python/iv_judgement.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "python"))
import iv_judgement as j  # noqa: E402

OUT = ROOT / "figdata/interviews-2/23-research-judgement"
OUT.mkdir(parents=True, exist_ok=True)
_, _, _, proxy, full = j.proxy_ranking()
rows = [f"{i + 1},{p:.4f},{f:.4f}" for i, (p, f) in enumerate(zip(proxy, full, strict=True))]
(OUT / "proxy.csv").write_text("recipe,proxy,full\n" + "\n".join(rows) + "\n", encoding="utf8")
