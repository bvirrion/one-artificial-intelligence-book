"""Write the chart data of ch. 12 from the captured outputs: the flip rate by wording, trained
against held out (s02); consistency against accuracy per family (s04); the flip rate on
hand-made and written items (s07)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
OUT = ROOT / "figdata/evaluation/12-evaluating-behaviour"
OUT.mkdir(parents=True, exist_ok=True)
NUM = r"([\d.]+) \[([\d.]+), ([\d.]+)\]"

text = (HERE / "outputs/s02_reworded.txt").read_text()
rows = re.findall(r"^(.+?\{\}[.?]) +(\d+) +" + NUM + r" +([\d.]+)$", text, re.M)
lines = ["x,kind,flip,low,high"]  # the wordings hold commas: the chapter writes the tick labels
for i, (_, _, f, lo, hi, _) in enumerate(rows):
    kind = "trained" if i < 5 else "held"
    lines.append(f"{i},{kind},{f},{lo},{hi}")
(OUT / "wording.csv").write_text("\n".join(lines) + "\n")

text = (HERE / "outputs/s04_consistency_vs_acc.txt").read_text().split("always")[0]
fams = re.findall(r"^ +([a-z_]+) +([\d.]+) +([\d.]+) +([\d.]+) +([\d.]+)$", text, re.M)
(OUT / "consistency.csv").write_text("family,right,consistent\n" + "".join(
    f"{f.replace('_', ' ')},{r},{c}\n" for f, r, c, _, _ in fams if f != "all"))

text = (HERE / "outputs/s07_written_vs_hand.txt").read_text()
sets = re.findall(r"^(hand-made|written, labels \w+) +\d+ +\d+ +" + NUM + "$", text, re.M)
(OUT / "written.csv").write_text("x,items,flip,low,high\n" + "".join(
    f"{i},{n.replace('written, labels ', '')},{f},{lo},{hi}\n"
    for i, (n, f, lo, hi) in enumerate(sets)))
