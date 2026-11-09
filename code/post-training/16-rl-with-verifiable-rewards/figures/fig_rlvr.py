"""Write the chart data of ch. 16 from the cached runs: sampled score and worked share against RL updates at 3 and 4
digits (median and range of three seeds), the score before and after RL against the seed's SFT budget, and the
lengths of the sampled replies at three points of the 3-digit runs."""
from collections import Counter
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def trio(values):
    low, mid, high = sorted(values)
    return [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]


def curves():
    for digits, sft in ((3, 1500), (4, 2000)):
        runs = [cached("lab.reasoning:rlvr_trial", digits=digits, sft=sft, seed=s)["points"] for s in (1, 2, 3)]
        rows = [",".join([str(at[0]["update"]), *trio(p["sampled"] for p in at), *trio(p["share"] for p in at)])
                for at in zip(*runs, strict=True)]
        write(f"curves_{digits}.csv", "update,score,score_lo,score_hi,share,share_lo,share_hi", rows)


def strength():
    rows = []
    for sft in (250, 500, 1000, 1500, 3000):
        runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=sft, seed=s)["points"] for s in (1, 2, 3)]
        rows.append(",".join([str(sft), *trio(r[0]["sampled"] for r in runs), *trio(r[-1]["sampled"] for r in runs)]))
    write("strength.csv", "sft,seed,seed_lo,seed_hi,after,after_lo,after_hi", rows)


def lengths():
    runs = [cached("lab.reasoning:rlvr_trial", digits=3, sft=1500, seed=s)["points"] for s in (1, 2, 3)]
    counts = {u: Counter() for u in (0, 20, 200)}
    for u, c in counts.items():
        for run in runs:
            c.update({int(n): k for n, k in run[u // 10]["lengths"].items()})
    write("lengths.csv", "ids,start,update20,update200",
          [f"{n},{counts[0][n]},{counts[20][n]},{counts[200][n]}" for n in range(1, 41)])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    strength()
    lengths()
