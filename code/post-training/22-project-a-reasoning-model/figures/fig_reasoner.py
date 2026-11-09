"""Write the chart data of ch. 22 from the cached runs: the sampled score, the worked share and
the mean reply length against updates at 2 and 3 digits (median and range of three seeds), and
the sampled score of five recipes at update 0 and 150: BASE and random weights, each with
the chapter's seed and with a longer one, and POCKET."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
RUNS = {2: {}, 3: {"digits": 3, "sft": 2000, "updates": 200}}


def trio(values):
    low, mid, high = sorted(values)
    return [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]


def curves():
    for digits, kw in RUNS.items():
        runs = [cached("lab.reasoner:project", **kw, seed=s)["points"] for s in (1, 2, 3)]
        keys = ("sampled", "share", "length")
        head = "update," + ",".join(f"{k},{k}_lo,{k}_hi" for k in keys)
        rows = [",".join([str(at[0]["update"]),
                          *(v for k in keys for v in trio(p[k] for p in at))])
                for at in zip(*runs, strict=True)]
        (OUT / f"curves_{digits}.csv").write_text("\n".join([head, *rows]) + "\n", "utf8")


def starts():
    runs = {"BASE": [cached("lab.reasoner:project", seed=s)["points"] for s in (1, 2, 3)],
            "random": [cached("lab.reasoner:project", seed=s, start="random")["points"]
                       for s in (1, 2, 3)],
            "BASE long": [cached("lab.reasoner:project", seed=s, sft=3000,
                                         lr=3e-4)["points"] for s in (1, 2, 3)],
            "random long": [cached("lab.reasoner:project", seed=s, start="random",
                                           sft=3000, lr=3e-4)["points"] for s in (1, 2, 3)],
            "POCKET": [cached("lab.reasoning:rlvr_trial", digits=2, sft=1500, seed=s)["points"]
                       for s in (1, 2, 3)]}
    rows = []
    for i, (name, three) in enumerate(runs.items()):
        for u in (0, 150):
            at = [next(p for p in run if p["update"] == u) for run in three]
            mid, low, high = (float(x) for x in trio(p["sampled"] for p in at))
            rows.append(f"{i + (0.18 if u else -0.18):.2f},{name},{u},{mid:.4f},"
                        f"{mid - low:.4f},{high - mid:.4f}")
    (OUT / "starts.csv").write_text("x,start,update,sampled,minus,plus\n" + "\n".join(rows)
                                    + "\n", "utf8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    starts()
