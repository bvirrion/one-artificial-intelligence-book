"""Figure data for chapter 20: one test episode's true pictures and the pixel and stochastic
models' predictions 1, 5, 10 and 20 steps ahead (frames.png); the error against the
distance ahead for the three models of pictures; and the planner's promised against real
returns. Every model is cached by the steps."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import metrics  # noqa: E402
import models  # noqa: E402
import numpy as np  # noqa: E402
import pendpix  # noqa: E402
import plan  # noqa: E402
import torch  # noqa: E402
from ahead import ahead  # noqa: E402
from lab.rl_control import swing  # noqa: E402
from PIL import Image  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
AHEAD = (1, 5, 10, 20)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


test = pendpix.record(n=20, seed=1)
pics, torques = torch.as_tensor(test["pictures"]), torch.as_tensor(test["torques"])
pixels = models.trained_pixels()
with torch.no_grad():                        # the pixel model on its own pictures
    two, rolled = pics[:, 10:12], []
    for k in range(1, 21):
        nxt = torch.sigmoid(pixels(two, torques[:, 10 + k]))
        two = torch.stack([two[:, 1], nxt], 1)
        rolled.append(nxt.numpy())
rolled = np.stack(rolled, 1)
latent = {kind: ahead(models.trained_world(kind), test)[0]
          for kind in ("deterministic", "stochastic")}
true = test["pictures"][:, 12:32]

SCALE, GAP = 4, 8                            # frames.png: 3 rows of 4 pictures, enlarged
sheet = np.ones((3 * 32 * SCALE + 2 * GAP, 4 * 32 * SCALE + 3 * GAP))
for row, frames in enumerate((true, rolled, latent["stochastic"])):   # rows of the figure
    for col, k in enumerate(AHEAD):
        big = np.kron(np.clip(frames[0, k - 1], 0, 1), np.ones((SCALE, SCALE)))
        y, x = row * (32 * SCALE + GAP), col * (32 * SCALE + GAP)
        sheet[y:y + 32 * SCALE, x:x + 32 * SCALE] = 1 - big            # the rod dark on white
        edge = sheet[y:y + 32 * SCALE, x:x + 32 * SCALE]                # a light grey frame
        edge[[0, -1], :] = np.minimum(edge[[0, -1], :], 0.7)
        edge[:, [0, -1]] = np.minimum(edge[:, [0, -1]], 0.7)
Image.fromarray((sheet * 255).round().astype(np.uint8)).save(OUT / "frames.png")

rows = []
for k in range(1, 21):
    rows.append([k] + [f"{metrics.error(f[:, k - 1], true[:, k - 1]):.4f}"
                       for f in (rolled, latent["deterministic"], latent["stochastic"])])
write("horizon.csv", ["k", "pixels", "deterministic", "stochastic"], rows)

world, g = models.trained_world("stochastic"), torch.Generator().manual_seed(0)
d, rows = pendpix.record(n=20, seed=3), []
for e in range(20):                          # as s07_exploit.py
    for t in range(0, 100, 10):
        chosen, promised = plan.best(world, d["pictures"][e, t:t + 2], g)
        state, total = d["states"][e, t + 1].astype(float), 0.0
        for torque in chosen:
            state, reward = swing(state, torque)
            total += reward
        rows.append([f"{promised:.1f}", f"{total:.1f}"])
write("exploit.csv", ["promised", "real"], rows)
