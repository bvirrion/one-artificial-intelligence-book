"""Chart data for ch. 6 (s09-s11): clusters of requests (one per distinct text) by the number of distinct accounts
that sent them, in bins, with how many hold an actor's request for the code and how many a private message."""
from pathlib import Path

import lab.abuse as ab

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/06-monitoring-and-enforcement-at-scale"
BINS = ((1, 1), (2, 2), (3, 4), (5, 9), (10, 49), (50, 199), (200, 10**6))


def main():
    tr = ab.traffic()
    rows = ab.clusters_by_text(tr)
    asked = {tr.texts[t] for t in set(tr.text[tr.probe & (tr.actor >= 0)].tolist())}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "clusters.csv", "w") as f:
        f.write("x,label,clusters,actor,private\n")
        for x, (lo, hi) in enumerate(BINS):
            inside = [r for r in rows if lo <= r[2] <= hi]
            label = str(lo) if lo == hi else (f"{lo}-{hi}" if hi < 10**6 else f"{lo}+")
            f.write(f"{x},{label},{len(inside)},{sum(r[0] in asked for r in inside)},"
                    f"{sum(r[0].startswith('Please remember') for r in inside)}\n")


if __name__ == "__main__":
    main()
