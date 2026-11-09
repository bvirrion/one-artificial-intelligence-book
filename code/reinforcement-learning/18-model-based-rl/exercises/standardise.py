"""Exercise 5: the two changes of s02 one at a time: predict the change or the next observation, from raw or
standardised inputs."""
import numpy as np
import torch
from _load import load
from torch import nn

ns = load("s02_delta.py")


class Model(nn.Module):
    def __init__(self, data, change, scale):
        super().__init__()
        x, d = np.concatenate([data[0], data[1]], axis=1), (data[2] - data[0]) if change else data[2]
        one, zero = np.ones_like(x[0]), np.zeros_like(x[0])
        stats = (x.mean(0), x.std(0), d.mean(0), d.std(0)) if scale else (zero, one, zero[:3], one[:3])
        for name, v in zip(("x_mean", "x_std", "d_mean", "d_std"), stats, strict=True):
            self.register_buffer(name, torch.from_numpy(np.asarray(v, np.float32)))
        self.net, self.change = ns["make_model"](), change

    def forward(self, x):
        return x[:, :3] * self.change + self.d_mean + self.d_std * self.net((x - self.x_mean) / self.x_std)

    def loss(self, x, y):
        return ((self.net((x - self.x_mean) / self.x_std) - (y - x[:, :3] * self.change - self.d_mean) / self.d_std)
                ** 2).mean()


rng = np.random.default_rng(0)
torch.manual_seed(0)
train, test = ns["collect"](50, rng), ns["collect"](10, rng)
change = ns["errors"](ns["make_model"](), test)[1]
for target in ("next obs", "change"):
    for inputs in ("raw", "standardised"):
        model = Model(train, target == "change", inputs == "standardised")
        err = ns["errors"](ns["fit"](model, train, rng), test)[0]
        print(f"{target:8s} from {inputs:12s} inputs: error {np.round(err, 4)}; share of the change "
              f"{np.round(err / change, 3)}")
