"""Write the chart data from the captured outputs: loss against bytes (s05, s09), loss against delay (s12) and step time
against the injected link rate (s11)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
KEYS = {"all-reduce": "allreduce", "local SGD, H = 8": "local8", "top 1 %": "topk", "top 1 % + feedback": "topkfb",
        "8 bits + feedback": "int8fb", "sign": "sign", "sign + feedback": "signfb"}
# The chart's label for each method, and where it sits from its mark (a TikZ anchor).
LABELS = {"allreduce": ("all-reduce", "south"), "local8": ("local H = 8", "north"), "topk": ("top 1 pc", "west"),
          "topkfb": ("top 1 pc + feedback", "west"), "int8fb": ("8 bits + feedback", "north"), "sign": ("sign", "west"),
          "signfb": ("sign + feedback (rate 0.25)", "west")}


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["method,bytes,loss,se,label,pos"]
    for name, sent, loss, se in re.findall(r"^(.{19})\s+\S+\s+([\d,]+)\s+(\S+) \+- (\S+)$", out("s09_ratio"), re.M):
        key = KEYS[name.strip()]
        rows.append(f"{key},{sent.replace(',', '')},{loss},{se},{LABELS[key][0]},{LABELS[key][1]}")
    (OUT / "methods.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    rows = ["local,bytes,loss"]
    for h, mb, loss in re.findall(r"^\s+(\d+)\s+(\S+)\s+(\S+)$", out("s05_local_sweep"), re.M):
        rows.append(f"{h},{float(mb) * 1e6 / 300:.0f},{loss}")
    (OUT / "local.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    lines = re.findall(r"^\s+(\S+)\s+(\S+)\s+((?:\S+\s+){7})\s*\d+$", out("s12_staleness"), re.M)
    columns = [f"m{m.replace('.', '')}r{r.replace('.', '')}" for m, r, _ in lines]
    values = [v.split() for _, _, v in lines]
    rows = ["position,delay," + ",".join(columns)]
    for i, delay in enumerate((0, 1, 2, 4, 8, 16, 32)):
        rows.append(f"{i},{delay}," + ",".join(v[i] for v in values))
    (OUT / "staleness.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    text = out("s11_injected")
    links = re.findall(r"(\d+) MB/s", text)
    found = {KEYS[m.strip()]: vals.split() for m, vals in re.findall(r"^(.{19}) (.*)$", text, re.M)
             if m.strip() in KEYS}
    rows = ["link," + ",".join(found)]
    for i, link in enumerate(links):
        rows.append(f"{link}," + ",".join(found[k][i] for k in found))
    (OUT / "links.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
