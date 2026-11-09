"""Exercise 4: a model of the angle itself, wrapped to [-pi, pi), and speed, in place of (cos, sin, speed). Its error
overall, and near the wrap."""
import numpy as np
import torch
from _load import load

ns = load("s02_delta.py", [('("x_std", x.std(0))', '("x_std", x.std(0) + 1e-6)'),
                            ('("d_std", d.std(0))', '("d_std", d.std(0) + 1e-6)')])  # the third column is constant


def as_angle(data):
    """(cos, sin, speed) observations rewritten as (angle, speed, 0): the constant third column keeps the model's
    shape."""
    def conv(o):
        return np.stack([np.arctan2(o[:, 1], o[:, 0]), o[:, 2], 0 * o[:, 2]], axis=1).astype(np.float32)
    return conv(data[0]), data[1], conv(data[2]), data[3]


rng = np.random.default_rng(0)
torch.manual_seed(0)
train, test = as_angle(ns["collect"](50, rng)), as_angle(ns["collect"](10, rng))
model = ns["fit"](ns["DeltaModel"](train), train, rng)
with torch.no_grad():
    pred = model(torch.from_numpy(np.concatenate([test[0], test[1]], axis=1))).numpy()
gap = np.abs(pred[:, 0] - test[2][:, 0])
across = np.abs(test[2][:, 0] - test[0][:, 0]) > np.pi  # the true angle jumped across the wrap
print(f"angle error, mean over {len(gap)} test steps: {np.degrees(gap.mean()):.2f} degrees; median "
      f"{np.degrees(np.median(gap)):.2f}")
print(f"steps that cross the wrap: {across.sum()} ({across.mean():.1%}); their mean error "
      f"{np.degrees(gap[across].mean()):.1f} degrees; the others' {np.degrees(gap[~across].mean()):.2f}")
true_gap = np.abs((pred[:, 0] - test[2][:, 0] + np.pi) % (2 * np.pi) - np.pi)
print(f"the same predictions scored on the circle: crossing steps {np.degrees(true_gap[across].mean()):.1f} degrees")
