"""Chart data: accuracy by kind of question, with the image and with a blank one, of stage 2
and of the planted bug (s07)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "generative-media" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
rows, label = {}, None
for line in (HERE / "outputs/s07_bug.txt").read_text(encoding="utf8").splitlines():
    if line.startswith(("stage2:", "bug:")):
        run = line.split(":")[0]
    elif line.strip().startswith(("with image", "blank image")):
        label = f"{run} {line.split('image')[0].strip()} image"
    if label and line.startswith(" "):
        for kind, value in re.findall(r"([a-z]+(?: word)?)\s+([\d.]+)", line):
            rows.setdefault(kind, {})[label] = value
with open(OUT / "accuracy.csv", "w", encoding="utf8") as f:
    labels = list(next(iter(rows.values())))
    f.write("kind," + ",".join(x.replace(" ", "_") for x in labels) + "\n")
    for kind, values in rows.items():
        f.write(f"{kind}," + ",".join(values[x] for x in labels) + "\n")
