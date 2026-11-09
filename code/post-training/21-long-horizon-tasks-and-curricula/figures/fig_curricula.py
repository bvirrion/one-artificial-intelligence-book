"""Write the chart data of ch. 21 from the cached runs: the score at 7 digits against updates
and the mean over the six lengths,
for five schedules (median and range of three seeds), the score at every length against updates
for the manual curriculum with and without replay (seed 1), and what the proposer asks for
against rounds under both rewards (seed 1), one column per arm."""
from pathlib import Path

from lab.sft import cached

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name
SCHEDULES = {"top": {"schedule": "top"}, "manual": {"schedule": "manual"},
             "uniform": {"schedule": "uniform"}, "bandit": {"schedule": "bandit"},
             "wideuniform": {"schedule": "uniform", "wide": True}}


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def trio(values):
    low, mid, high = sorted(values)
    return [f"{mid:.4f}", f"{low:.4f}", f"{high:.4f}"]


def schedules():
    for name, kw in SCHEDULES.items():
        runs = [cached("lab.curricula:run", seed=s, **kw)["rows"] for s in (1, 2, 3)]
        rows = [",".join([str(at[0]["update"]), *trio(r["scores"]["7"] for r in at),
                          *trio(sum(r["scores"].values()) / 6 for r in at)])
                for at in zip(*runs, strict=True)]
        write(f"top_{name}.csv", "update,score,score_lo,score_hi,mean,mean_lo,mean_hi",
              ["0,0,0,0,0,0,0", *rows])


def heat():
    for name, kw in (("noreplay", {}), ("replay", {"replay": 0.2})):
        rows = cached("lab.curricula:run", schedule="manual", seed=1, **kw)["rows"]
        out = [f"{r['update']},{k},{r['scores'][str(k)]:.2f}"
               for k in range(2, 8) for r in rows]
        write(f"heat_{name}.csv", "update,digits,score", out)


def proposer():
    for how in ("fail", "learnable"):
        out = cached("lab.curricula:selfplay", how=how, seed=1)
        rows = []
        for r in out["rows"]:
            p = r["probs"]
            rows.append(",".join([str(r["round"]), *(f"{x:.4f}" for x in p)]))
        write(f"proposer_{how}.csv", "round,c0,c1,c2,c3,long", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    schedules()
    heat()
    proposer()
