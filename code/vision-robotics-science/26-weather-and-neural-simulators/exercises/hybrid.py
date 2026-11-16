"""Exercise 8: a hybrid. The numerical model's step plus a learned correction, trained one
step at a time on the truth's 50 runs (about three minutes, not cached); its errors at one,
five and ten days against the numerical model and the learned stepper alone."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import l96  # noqa: E402
import numpy as np  # noqa: E402
import stepper  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)


def numerical(x):                                  # l96.coarse, in torch
    for _ in range(3):
        roll = [torch.roll(x, s, -1) for s in (-1, 2, 1)]
        x = x + l96.DT / 3 * ((roll[0] - roll[1]) * roll[2] - x + 7.0)
    return x


class Hybrid(stepper.Stepper):
    def forward(self, x):                          # numerical step + learned correction
        near = torch.stack([torch.roll(x, s, -1) for s in (2, 1, 0, -1, -2)], -1)
        fix = self.net((near - stepper.MEAN) / stepper.SPREAD)[..., 0]
        return numerical(x) + l96.DT * fix


runs = torch.tensor(stepper.training_runs(), dtype=torch.float32)
torch.manual_seed(0)
model, g = Hybrid(), torch.Generator().manual_seed(0)
opt = torch.optim.Adam(model.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 8000)
for _ in range(8000):
    t = torch.randint(0, len(runs) - 1, (128,), generator=g)
    r = torch.randint(0, runs.shape[1], (128,), generator=g)
    loss = ((model(runs[t, r]) - runs[t + 1, r]) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
model.eval()
LEADS = (4, 20, 40)
test = stepper.test_runs()
forecasts = {"numerical": l96.coarse, "learned (1)": stepper.as_function(stepper.trained()),
             "hybrid": stepper.as_function(model)}
for name, step in forecasts.items():
    out = stepper.forecast(step, test[0], LEADS)
    err = [np.sqrt(((out[k] - test[lead]) ** 2).mean()) for k, lead in enumerate(LEADS)]
    print(f"{name:12s}: 1 day {err[0]:.2f}, 5 days {err[1]:.2f}, 10 days {err[2]:.2f}")
