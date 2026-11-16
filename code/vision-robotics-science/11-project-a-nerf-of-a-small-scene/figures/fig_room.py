"""Figures of ch. 11: cameras.csv (every camera's centre and its distance from the vertical
axis, by group: the training ring, the second ring and the held-out ones), renders.png (the
view from above: the truth, the first run, the second ring at 3,500 steps, the passing run,
and the passing run on poses off by one degree), curves.csv (PSNR from above against minutes
of training for each run) and surfaces.csv (PSNR from above over each surface's pixels,
first run and passing run)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
sys.path.insert(0, str(HERE / "steps"))
SCALE = 3
RUNS = {"first": {}, "ring2": {"high": 20}, "L4": {"L": 4}, "penalty": {"reg": 1e-3},
        "grid": {"grid": True}, "pass": {"high": 20, "grid": True, "steps": 15000}}

if __name__ == "__main__":
    import roomnerf as r
    OUT.mkdir(parents=True, exist_ok=True)
    held = r.held_out()
    rows = ["g,x,y,z,r"]                     # g: 0 training ring, 1 second ring, 2 above, 3 held-out ring
    for g, cams in enumerate((r.cameras(), r.cameras(0, 20), held["above"], held["ring"])):
        for c in cams:
            x, y, z = -c.R.T @ c.t
            rows.append(f"{g},{x:.3f},{y:.3f},{z:.3f},{np.hypot(x, y):.3f}")
    (OUT / "cameras.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

    above = held["above"][0]
    truth = r.views([above])[0]
    models = {k: r.trained(**v) for k, v in RUNS.items()}
    noisy = r.trained(high=20, grid=True, steps=15000, noise=1.0)
    tiles = [truth] + [r.render(m, above, m.grid) for m in (models["first"], models["ring2"],
                                                           models["pass"], noisy)]
    big = [np.kron(np.clip(a, 0, 1), np.ones((1, SCALE, SCALE))).transpose(1, 2, 0) for a in tiles]
    gap = np.ones((64 * SCALE, 6, 3))
    sheet = np.concatenate([x for b in big for x in (b, gap)][:-1], 1)
    Image.fromarray((sheet * 255).round().astype(np.uint8)).save(OUT / "renders.png")

    lines = ["k,run,step,minutes,above"]       # k: the run's index in RUNS, for filtering
    for k, (name, m) in enumerate(models.items()):
        lines += [f"{k},{name},{h[0]},{h[4] / 60:.3f},{h[2]:.2f}" for h in m.history]
    (OUT / "curves.csv").write_text("\n".join(lines) + "\n", encoding="utf8")

    label = r.surfaces(above)
    lines = ["surface,pixels,first,pass"]
    for k, name in enumerate(r.SURFACES):
        err = [((r.render(m, above, m.grid) - truth) ** 2).mean(0)[label == k].mean()
               for m in (models["first"], models["pass"])]
        scores = ",".join(f"{10 * np.log10(1 / e):.2f}" for e in err)
        lines.append(f"{name.replace(', ', ' and ')},{(label == k).sum()},{scores}")
    (OUT / "surfaces.csv").write_text("\n".join(lines) + "\n", encoding="utf8")
    for f in ("curves.csv", "surfaces.csv"):
        print((OUT / f).read_text(encoding="utf8"))
