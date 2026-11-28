"""Dynamic loss scaling written by hand, checked against torch.amp.GradScaler on the same
float16 run: 60 steps at k = 256, a first scale of 2^32 that overflows, growth after 10."""
import torch
from precision_runs import run


class DynamicScaler:
    """Skip the update and halve the scale on an inf or NaN; double it after `interval` good
    steps in a row."""

    def __init__(self, init_scale=2.0**16, growth_interval=2000):
        self.s, self.interval, self.good, self.found_inf = init_scale, growth_interval, 0, False

    def get_scale(self):
        return self.s

    def scale(self, loss):
        return loss * self.s

    def step(self, opt):
        params = [p for group in opt.param_groups for p in group["params"]]
        self.found_inf = not all(bool(torch.isfinite(p.grad).all()) for p in params)
        if not self.found_inf:
            for p in params:
                p.grad /= self.s  # unscale: the update sees the true gradient
            opt.step()

    def update(self):
        self.good = 0 if self.found_inf else self.good + 1
        if self.found_inf:
            self.s /= 2
        elif self.good == self.interval:
            self.s, self.good = self.s * 2, 0


class Recorded:  # any scaler, with the scale it chose after every step
    def __init__(self, inner):
        self.inner, self.history = inner, []

    def get_scale(self):
        return self.inner.get_scale()

    def scale(self, loss):
        return self.inner.scale(loss)

    def step(self, opt):
        self.inner.step(opt)

    def update(self):
        self.inner.update()
        self.history.append(self.inner.get_scale())


ours = Recorded(DynamicScaler(2.0**32, growth_interval=10))
torchs = Recorded(torch.amp.GradScaler("cpu", init_scale=2.0**32, growth_interval=10))
a, skips_a = run("float16", steps=60, k=256, scaler=ours, every=10)
b, skips_b = run("float16", steps=60, k=256, scaler=torchs, every=10)
print(f"skipped: ours {skips_a}, GradScaler {skips_b}; scales equal at every step: "
      f"{ours.history == torchs.history}; losses equal: {a == b}")
changes = [(i + 1, s) for i, s in enumerate(ours.history) if i == 0 or s != ours.history[i - 1]]
pairs = [f"{i}: 2^{int(s).bit_length() - 1}" for i, s in changes]
for row in range(0, len(pairs), 8):
    print(("scale after step " if row == 0 else " " * 17) + ", ".join(pairs[row:row + 8]))
print("loss every 10 steps: " + " ".join(f"{loss:.3f}" for _, loss in a))
