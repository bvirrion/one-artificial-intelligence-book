"""Chart data: the detector's AUC on the GAN vocoder's test clips after each change (s08)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
text = (HERE / "outputs/s08_laundering.txt").read_text(encoding="utf8")
rows = re.findall(r"^(.+?)\s+AUC (\d\.\d+)$", text, re.M)
with open(OUT / "launder.csv", "w", encoding="utf8") as f:
    f.write("change,auc\n")
    for name, auc in rows:
        f.write(f"{name},{auc}\n")
