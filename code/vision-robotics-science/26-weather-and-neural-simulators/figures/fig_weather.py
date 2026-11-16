"""Figure data for chapter 26: error and skill by lead for every forecast; one Burgers front
at 1,024 points with the operator's answers at 64 and 1,024; and the ensemble's error and
spread by lead. The steppers and the operator are cached by the steps."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import burgers  # noqa: E402
import fno  # noqa: E402
import l96  # noqa: E402
import numpy as np  # noqa: E402
import stepper  # noqa: E402
import torch  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


leads = list(range(2, 61, 2))
test = stepper.test_runs(steps=60)
mean = stepper.training_runs().mean()
runs = {"persistence": np.stack([test[0]] * len(leads)),
        "climatology": np.full((len(leads), *test[0].shape), mean),
        "numerical": stepper.forecast(l96.coarse, test[0], leads)}
for unroll in (1, 4):
    step = stepper.as_function(stepper.trained(unroll=unroll))
    runs[f"learned{unroll}"] = stepper.forecast(step, test[0], leads)
mse = {k: [((v[i] - test[lead]) ** 2).mean() for i, lead in enumerate(leads)]
       for k, v in runs.items()}
names = list(runs)
write("rmse.csv", ["days", *names], [[lead / 4] + [f"{np.sqrt(mse[k][i]):.4f}" for k in names]
                                     for i, lead in enumerate(leads)])
write("skill.csv", ["days", *names],
      [[lead / 4] + [f"{1 - mse[k][i] / mse['climatology'][i]:.4f}" for k in names]
       for i, lead in enumerate(leads)])

model = fno.trained()
x, y = burgers.pairs(range(5000, 5200), n=1024)
dx = 2 * np.pi / 1024
k = int(np.argmax(np.abs(np.diff(y, axis=1)).max(1)))          # the steepest front
with torch.no_grad():
    fine = model(torch.tensor(x[k:k + 1], dtype=torch.float32))[0].numpy()
    coarse = model(torch.tensor(x[k:k + 1, ::16], dtype=torch.float32))[0].numpy()
write("front_fine.csv", ["x", "truth", "fno"],
      [[f"{i * dx:.4f}", f"{y[k, i]:.4f}", f"{fine[i]:.4f}"] for i in range(1024)])
write("front_coarse.csv", ["x", "fno"],
      [[f"{i * 16 * dx:.4f}", f"{coarse[i]:.4f}"] for i in range(64)])

lead_e = list(range(2, 41, 2))
rng = np.random.default_rng(0)
starts = test[0][None] + 0.1 * rng.normal(size=(20, *test[0].shape))
members = stepper.forecast(stepper.as_function(stepper.trained(unroll=4)), starts, lead_e)
write("ensemble.csv", ["days", "member", "mean", "spread"],
      [[lead / 4, f"{np.sqrt(((members[i, 0] - test[lead]) ** 2).mean()):.4f}",
        f"{np.sqrt(((members[i].mean(0) - test[lead]) ** 2).mean()):.4f}",
        f"{np.sqrt(members[i].var(0, ddof=1).mean()):.4f}"] for i, lead in enumerate(lead_e)])
