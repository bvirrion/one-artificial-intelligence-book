"""The comparison: three policies under four failure models at four scales, 40 runs each with common random
numbers. One failure in five destroys local storage, everywhere. The overhead is the lost compute per machine-hour
of work; its standard error is in brackets."""
import math
import statistics

from lab.clustersim import Job, Machines, fixed, simulate, two_level
from s05_formula import MEAN
from s06_young import RESTART, SAVE

LOCAL = 1 / 60
MODELS = {"exponential": {}, "racks of 16": {"rack": 16, "correlated": 0.5}, "Weibull 0.7": {"shape": 0.7},
          "one bad machine": {"bad": 1, "bad_factor": 100.0}}
SCALES = (124, 500, 1000, 2000)


def policies(n):
    mtbf = MEAN / n
    local = math.sqrt(2 * LOCAL * mtbf)
    every = max(1, round(math.sqrt(2 * SAVE * mtbf / 0.2) / local))  # a remote save at Young's for hard failures
    return {"Young": (fixed(math.sqrt(2 * SAVE * mtbf)), None),
            "Young, cordon at 2": (fixed(math.sqrt(2 * SAVE * mtbf)), 2), "two levels": (two_level(local, every), None)}


def compare(seeds=range(40)):
    table = {}
    for model, mech in MODELS.items():
        for n in SCALES:
            machines = Machines(n, MEAN, hard=0.2, **mech)
            for name, (policy, cordon) in policies(n).items():
                job = Job(200.0, SAVE, RESTART, local=LOCAL)
                runs = [simulate(machines, job, policy, seed=s, cordon=cordon).overhead for s in seeds]
                table[model, name, n] = (statistics.mean(runs), statistics.stdev(runs) / math.sqrt(len(runs)))
    return table


if __name__ == "__main__":
    table = compare()
    print(f"{'failures':16} {'policy':19}" + "".join(f"{n:>16}" for n in SCALES))
    for model in MODELS:
        for name in policies(SCALES[0]):
            print(f"{model:16} {name:19}" + "".join(f"{table[model, name, n][0]:9.3f} ({table[model, name, n][1]:.3f})"
                                                    for n in SCALES))
