"""Write the chart data, all simulated: the overhead against the interval on 124 machines, simulated for exponential
and Weibull lifetimes against chapter 14's formula (acceptance); the lost compute of each policy under each failure
model on 1,000 machines (s12's table); the best interval against the number of machines, by the formula and by a
sweep of the simulator under Weibull lifetimes; and the weekend problem's policy frontier."""
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "distributed" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
sys.path.insert(0, str(HERE / "exercises"))
from lab.clustersim import Job, Machines, exact_overhead, fixed, simulate  # noqa: E402
from s05_formula import MEAN  # noqa: E402
from s06_young import RESTART, SAVE  # noqa: E402
from s12_compare import MODELS, compare  # noqa: E402
from weekend import MODELS as FRONTIER_MODELS  # noqa: E402
from weekend import REMOTE, point  # noqa: E402


def mean_se(runs):
    return statistics.mean(runs), statistics.stdev(runs) / math.sqrt(len(runs))


def acceptance(n=124):
    mtbf = MEAN / n
    curve = ["T,formula"] + [f"{t / 100:.2f},{exact_overhead(t / 100, SAVE, mtbf, RESTART):.4f}"
                             for t in range(40, 1001, 5)]
    points = ["T,exp,exp_se,weib,weib_se"]
    for t in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        row = [t]
        for shape in (1.0, 0.7):
            runs = [simulate(Machines(n, MEAN, shape=shape), Job(400.0, SAVE, RESTART), fixed(t), seed=s).overhead
                    for s in range(100)]
            row += mean_se(runs)
        points.append(",".join(f"{x:.4f}" for x in row))
    return curve, points


def lost_by_policy(n=1000):
    table = compare()
    rows = ["model,young,young_se,cordon,cordon_se,two,two_se"]
    for i, model in enumerate(MODELS):
        cells = [table[model, p, n] for p in ("Young", "Young, cordon at 2", "two levels")]
        rows.append(f"{i}," + ",".join(f"{m:.4f},{se:.4f}" for m, se in cells))
    return rows


def best_t():
    rows = ["n,young,formula,weibull"]
    for n in (124, 250, 500, 1000, 2000):
        mtbf = MEAN / n
        young = math.sqrt(2 * SAVE * mtbf)
        formula = min((exact_overhead(t / 1000, SAVE, mtbf, RESTART), t / 1000) for t in range(1, 10_000))[1]
        sweep = {}
        for f in (0.4, 0.5, 0.6, 0.7, 0.85, 1.0):
            job = Job(200.0, SAVE, RESTART)
            sweep[f] = statistics.mean(simulate(Machines(n, MEAN, shape=0.7), job, fixed(young * f), seed=s).overhead
                                       for s in range(40))
        rows.append(f"{n},{young:.4f},{formula:.4f},{young * min(sweep, key=sweep.get):.4f}")
    return rows


def frontier():
    files = {}
    for model in FRONTIER_MODELS:
        rows = ["C,one,two,diff,se"]
        for minutes in REMOTE:
            rows.append(f"{minutes}," + ",".join(f"{x:.4f}" for x in point(model, minutes)))
        files[model.split()[0].lower()] = rows
    return files


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    curve, points = acceptance()
    (OUT / "formula.csv").write_text("\n".join(curve) + "\n")
    (OUT / "simulated.csv").write_text("\n".join(points) + "\n")
    (OUT / "policies.csv").write_text("\n".join(lost_by_policy()) + "\n")
    (OUT / "best_t.csv").write_text("\n".join(best_t()) + "\n")
    for name, rows in frontier().items():
        (OUT / f"frontier_{name}.csv").write_text("\n".join(rows) + "\n")
