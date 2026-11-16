"""Figure data for chapter 16: the slide distance against the time step in both contact
models (s04, s06), the bouncing ball's energy in flight at three steps (s01, s09), and the arm-and-block
scene of lab/arm_contact.py at three moments of the strike of s08."""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.arm_contact import PushScene, reach_torque  # noqa: E402
from s01_drop import G, drop  # noqa: E402
from s04_friction import slide  # noqa: E402
from s06_impulse import slide_impulse  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


steps = np.geomspace(1e-4, 5e-2, 19)
write("slide.csv", ["dt_ms", "smoothed", "impulse"],
      [[f"{dt * 1000:.4f}", f"{slide(1.0, dt=dt)[-1] * 100:.3f}",
        f"{slide_impulse(1.0, dt=dt)[-1] * 100:.3f}"] for dt in steps])

rows = []
for dt in (1e-3, 1.5e-2, 1.9e-2):
    y = np.r_[1.0, drop(1e4, c=20.0, dt=dt, seconds=10.0)]
    v = np.diff(y) / dt                              # exact for semi-implicit Euler
    y, t = y[1:], (np.arange(len(y) - 1) + 1) * dt
    energy = (G * y + v**2 / 2) / G                  # in flight, over the drop's m g h
    keep = (y > 0) & (np.arange(len(y)) % max(1, int(round(0.02 / dt))) == 0)
    rows += [[f"{dt * 1000:.0f}", f"{a:.3f}", f"{max(e, 1e-5):.6g}"]
             for a, e in zip(t[keep], energy[keep], strict=True)]
write("energy.csv", ["dt_ms", "t", "ratio"], rows)

scene, frames = PushScene(), []
for k in range(300):
    t = k * scene.dt
    if k in (0, 115, 299):
        frames.append(scene.render(size=128, target=1.2, extent=1.3))
    x = 0.8 + (t - 1.0) if 1.0 <= t < 1.3 else 0.8
    scene.step(reach_torque(scene.arm, scene.q, scene.qd, (x, scene.table_y + 0.05)))
gap = np.ones((3, 128, 6), np.float32)
strip = np.concatenate([frames[0], gap, frames[1], gap, frames[2]], axis=2)
image = (strip.transpose(1, 2, 0) * 255).round().astype(np.uint8)
Image.fromarray(image).resize((image.shape[1] * 2, 256), Image.NEAREST).save(OUT / "scene.png")
