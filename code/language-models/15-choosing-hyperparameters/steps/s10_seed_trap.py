import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from grid import run  # noqa: E402

LRS = (1e-3, 1.5e-3, 2e-3, 3e-3, 4e-3, 5e-3, 6e-3, 8e-3)
val = {(lr, seed): run(seed, lr=lr)["val"] for lr in LRS for seed in (1, 2, 3)}
print("learning rate   " + "   ".join(f"seed {s}" for s in (1, 2, 3)))
for lr in LRS:
    print(f"{lr:13.1e} " + " ".join(f"{val[lr, s]:8.4f}" for s in (1, 2, 3)))


def lead(rates, chosen, seeds):
    """How far the chosen rate is below the mean of the rates, on the given seeds."""
    return statistics.mean(val[r, s] for r in rates for s in seeds) - statistics.mean(val[chosen, s] for s in seeds)


for rates in (LRS, (4e-3, 5e-3, 6e-3)):
    print(f"choosing among {len(rates)} rates on one seed, then rerunning the winner on the other two:")
    for seed in (1, 2, 3):
        best = min(rates, key=lambda r: val[r, seed])
        fresh = [s for s in (1, 2, 3) if s != seed]
        print(f"  seed {seed} picks {best:.0e}: lead {lead(rates, best, [seed]):+.4f} on its seed, "
              f"{lead(rates, best, fresh):+.4f} on fresh seeds")
