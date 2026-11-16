"""Figure data for chapter 18: the sim-trained policy's success on 'sim' with one of the
robot's parameters at a time; success in each simulator by training method over five seeds;
and success against the width of the randomised ranges, three or five seeds a width."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import pair  # noqa: E402
import sac  # noqa: E402
from randomise import ranges  # noqa: E402
from robot import real  # noqa: E402
from trials import success  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def trained(width, seed):
    return sac.trained(ranges(width) if width else {}, seed=seed)


policy, rows = trained(0, 0), []
for k, (field, value) in enumerate(real()._asdict().items()):
    rows.append([field, k + 1, f"{success(policy, pair.sim()._replace(**{field: value})):.2f}"])
rows.append(["all", 6, f"{success(policy, real()):.2f}"])
write("factors.csv", ["factor", "position", "success"], rows)

rows = []
for k, width in enumerate((0, 1)):
    for seed in range(5):
        p = trained(width, seed)
        rows.append([k, seed, f"{success(p, pair.sim()):.2f}", f"{success(p, real()):.2f}"])
write("methods.csv", ["method", "seed", "sim", "real"], rows)

rows, means = [], []
for width in (0, 0.25, 0.5, 0.75, 1, 1.5, 2.5):
    scores = [(success(p, pair.sim()), success(p, real()))
              for p in (trained(width, s) for s in range(5 if width in (0, 1) else 3))]
    rows += [[width, f"{s:.2f}", f"{r:.2f}"] for s, r in scores]
    means.append([width, f"{sum(s for s, _ in scores) / len(scores):.3f}",
                  f"{sum(r for _, r in scores) / len(scores):.3f}"])
write("width.csv", ["width", "sim", "real"], rows)
write("width_mean.csv", ["width", "sim", "real"], means)
