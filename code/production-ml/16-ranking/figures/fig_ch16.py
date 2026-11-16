"""Chart data for chapter 16: click rate by position (logged, randomised, the simulator's
truth), nDCG at 10 of the chapter's rankers, and the purchase-return frontier."""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "production-ml" / HERE.name
SRC = (HERE / "steps" / "s11_objectives.py").read_text(encoding="utf8")
WEIGHTS = (0, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50)


def ndcg_rows():
    """The nDCG values the steps printed, read from their captured outputs."""
    rows = []
    for step, wanted in (("s03_dcg", ("random order",)),
                         ("s05_lambdamart", ("today's ranker", "pointwise", "pairwise", "LambdaMART")),
                         ("s09_ipw", ("logged clicks, IPW", "randomised clicks"))):
        for line in (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8").splitlines():
            for name in wanted:
                if line.strip().startswith(name + " ") and not line.strip().startswith(name + ","):
                    rows.append((name, float(line.split()[-1])))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ns: dict = {}
    exec(compile(SRC[:SRC.index("print(f\"logged:")], "s11_objectives.py", "exec"), ns)
    with (OUT / "position.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["position", "logged", "randomised", "truth"])
        logged, rand = ns["click"].mean(axis=0), ns["randomised"]["click"].mean(axis=0)
        for k in range(ns["PAGE"]):
            w.writerow([k + 1, f"{logged[k]:.4f}", f"{rand[k]:.4f}", f"{ns['truth'][k]:.4f}"])
    with (OUT / "ndcg.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "model", "ndcg"])
        for i, (name, value) in enumerate(ndcg_rows()):
            w.writerow([i + 1, name.replace(", ", " with "), f"{value:.4f}"])
    rows = [("clicks", ns["click_score"])] + [
        (wt, np.log(ns["p_buy"]) - wt * ns["returns"][ns["test_cand"]]) for wt in WEIGHTS]
    out_rows = []
    for wt, score in rows:
        top = np.take_along_axis(ns["test_cand"], np.argsort(-score, axis=1, kind="stable")[:, :ns["PAGE"]], axis=1)
        out = ns["world"].show(ns["test_users"], top, day=ns["test_days"], seed=12)
        out_rows.append([wt] + [f"{100 * out[k].sum(axis=1).mean():.2f}" for k in ("click", "purchase", "returned")])
    for name, keep in (("frontier.csv", lambda r: r[0] != "clicks"), ("clicks_only.csv", lambda r: r[0] == "clicks")):
        with (OUT / name).open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["weight", "clicks", "purchases", "returns"])
            w.writerows(r for r in out_rows if keep(r))

if __name__ == "__main__":
    main()
