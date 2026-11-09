"""Chart data from the captured outputs: the pages left after each stage on the crawl the pipeline was built on and on
the unseen one, and the share of each planted class the pipeline removed from the unseen crawl, with its target.

It reads outputs/s10_report.txt and s15_unseen.txt, so it reruns nothing.
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "pretraining" / HERE.name
STAGES = ("read", "extract", "language", "quality", "dedup", "privacy", "shards")
CLASS = re.compile(r"^(.+?)\s+([\d,]+)\s+([\d,]+)\s+([\d.]+)\s+(\d+)%$")


def lines(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines()


def funnel(step):
    """stage -> (in, out), from a captured funnel table."""
    rows = {}
    for line in lines(step):
        f = line.split()
        if f and f[0] in STAGES and len(f) >= 4:
            rows[f[0]] = (int(f[1].replace(",", "")), int(f[3].replace(",", "")))
    return rows


def classes(step):
    """planted class -> (share removed, target), from the captured table of s15."""
    out = {}
    for line in lines(step):
        m = CLASS.match(line.strip())
        if m:
            out[m.group(1)] = (m.group(4), int(m.group(5)) / 100)
    return out


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    seen, unseen = funnel("s10_report"), funnel("s15_unseen")
    with open(OUT / "funnel.csv", "w", encoding="utf8") as f:
        f.write("x,stage,seen,unseen\n")
        f.write(f"0,input,{seen['read'][0] / 1000:.3f},{unseen['read'][0] / 1000:.3f}\n")
        for i, stage in enumerate(STAGES[:-1], start=1):
            f.write(f"{i},{stage},{seen[stage][1] / 1000:.3f},{unseen[stage][1] / 1000:.3f}\n")
    with open(OUT / "classes.csv", "w", encoding="utf8") as f:
        f.write("x,class,share,target\n")
        for i, (name, (share, target)) in enumerate(classes("s15_unseen").items()):
            f.write(f"{i},{name},{share},{target:.2f}\n")
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))
