"""Exact data for chapter 20's charts, from the steps' generator and formulas: quantiles of input and output tokens
for chat and agent turns; one 40-turn session's cumulative input bill without a cache, with one, and with one miss;
and the cost of a pause, per token of context, for three ways of handling a time to live."""
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
st = runpy.run_path(str(HERE / "steps" / "s06_keep_warm.py"), run_name="figure")
S, G, N = 3000, 865, 40  # the problem's session: system prompt, tokens added a turn, turns
READ, WRITE = st["READ"], st["WRITE"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    turns = {kind: st["sessions"](kind, 1000) for kind in ("chat", "agent")}
    rows = ["q,chat_in,agent_in,chat_out,agent_out"]
    for q in range(2, 100, 2):
        cols = [np.percentile([getattr(r, f) for r in turns[k]], q)
                for f in ("prompt", "output") for k in ("chat", "agent")]
        rows.append(f"{q}," + ",".join(f"{c:.0f}" for c in cols))
    (OUT / "lengths.csv").write_text("\n".join(rows) + "\n")
    rows, sums = ["turn,none,cache,miss"], [0.0, 0.0, 0.0]
    for k in range(N):
        p = S + G * (k + 1)
        hit = READ * (p - G) + WRITE * G if k else READ * S + WRITE * (p - S)
        miss = READ * S + WRITE * (p - S)
        for i, c in enumerate((p, hit, miss if k == 20 else hit)):
            sums[i] += c
        rows.append(f"{k + 1}," + ",".join(f"{x / 1000:.1f}" for x in sums))
    (OUT / "session_cost.csv").write_text("\n".join(rows) + "\n")
    rows = ["minutes,pay,warm,hour"]
    for m in np.arange(0, 75.5, 0.5):
        s = 60 * m
        pay = READ if s <= 300 else WRITE
        warm = READ * (1 + s // 270)
        hour = READ if s <= 3600 else 2.0
        rows.append(f"{m:.1f},{pay:.2f},{warm:.2f},{hour:.2f}")
    (OUT / "pause.csv").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
