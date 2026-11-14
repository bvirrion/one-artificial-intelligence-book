"""Chart data for ch. 6 (s05-s06): the spread actor A4 day by day, seen per request (share of its probes flagged so
far), per account (share of its 40 accounts the per-account test has flagged) and as one linked group (0 or 1)."""
from pathlib import Path

import lab.abuse as ab
import numpy as np

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/06-monitoring-and-enforcement-at-scale"


def main():
    tr = ab.traffic()
    score = ab.code_classifier()
    sig = ab.signals(tr, score, ab.threshold(score, 0.01))
    flag = sig["code"] | sig["junk"]
    p0, p1, alpha = flag.mean(), 0.05, 1e-3
    a4 = tr.actor == 3
    own = tr.owner()
    acc = ab.sprt(tr.account, flag, p0, p1, alpha)
    group = ab.link_accounts(tr, sig["junk"])
    unit = np.array([group[a] for a in tr.account.tolist()])
    linked = ab.sprt(unit, flag, p0, p1, alpha)
    mine = [a for a in own if own[a] == 3]
    g = linked[group[mine[0]]]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "detection.csv", "w") as f:
        f.write("day,request,account,linked\n")
        for d in range(1, 15):
            upto = a4 & tr.probe & (tr.day < d)
            req = flag[upto].sum() / max(1, upto.sum())
            accounts = sum(acc[a][0] and tr.day[acc[a][1]] < d for a in mine) / len(mine)
            f.write(f"{d},{req:.4f},{accounts:.4f},{int(g[0] and tr.day[g[1]] < d)}\n")


if __name__ == "__main__":
    main()
