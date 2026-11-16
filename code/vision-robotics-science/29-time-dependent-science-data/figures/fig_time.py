"""Figure data for chapter 29: the star's readings folded at the true period and at an alias;
the periodograms of the window and of the data; the neural ODE and the GRU on the
oscillator, with extrapolation; total mass against time for the learned field and flux."""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
import numpy as np  # noqa: E402
import odes  # noqa: E402
import stars  # noqa: E402
import torch  # noqa: E402

OUT = HERE.parents[2] / "figdata/vision-robotics-science" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


t, y = stars.observe(np.random.default_rng(29))
write("folded.csv", ["t", "y", "phase_true", "phase_alias"],
      [[round(a, 3), round(b, 4), round((a / 3.7) % 1, 4), round((a / (1 / 1.2703)) % 1, 4)]
       for a, b in zip(t, y, strict=True)])
freqs = np.linspace(0.05, 2.05, 4001)
window = np.abs(np.exp(2j * np.pi * np.outer(freqs, t)).sum(1)) ** 2 / len(t) ** 2
power = stars.lomb_scargle(t, y, freqs)
write("periodogram.csv", ["f", "window", "data"],
      [[round(f, 5), round(w, 4), round(p, 4)] for f, w, p in zip(freqs, window, power,
                                                                   strict=True)])

rng = np.random.default_rng(8)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 15, 29)]), dtype=torch.float32)
z0 = torch.tensor([1.0, 0.0])
obs = odes.observe(odes.oscillator, times, z0, 0.02, rng)
write("ode_obs.csv", ["t", "x"], [[round(float(a), 3), round(float(b), 4)]
                                  for a, b in zip(times, obs[:, 0], strict=True)])
grid = torch.linspace(0, 30, 301)
torch.manual_seed(0)
field = odes.Field()
odes.fit(field, times, obs, 0.1, steps=800)
with torch.no_grad():
    truth = odes.integrate(odes.oscillator, z0, grid, 0.01)
    ode = odes.integrate(field, obs[0], grid, 0.1)
torch.manual_seed(0)
cell, head = torch.nn.GRUCell(3, 32), torch.nn.Linear(32, 2)
opt = torch.optim.Adam([*cell.parameters(), *head.parameters()], 1e-2)


def step(z, dt, h):
    h = cell(torch.cat([z, dt.view(1)]).view(1, 3), h)
    return z + head(h)[0] * dt, h


for _ in range(800):
    h, loss = torch.zeros(1, 32), 0.0
    for k, dt in enumerate(torch.diff(times)):
        pred, h = step(obs[k], dt, h)
        loss = loss + ((pred - obs[k + 1]) ** 2).mean() / (len(times) - 1)
    opt.zero_grad()
    loss.backward()
    opt.step()
gru = {}
with torch.no_grad():
    h = torch.zeros(1, 32)
    for k, dt in enumerate(torch.diff(times)):
        _, h = step(obs[k], dt, h)
    z, last = obs[-1], times[-1]
    for g in grid[grid > last]:
        z, h = step(z, g - last, h)
        last = g
        gru[round(float(g), 2)] = float(z[0])
write("ode.csv", ["t", "truth", "ode", "gru"],
      [[round(float(g), 2), round(float(a[0]), 4), round(float(b[0]), 4),
        round(gru.get(round(float(g), 2), float("nan")), 4)]
       for g, a, b in zip(grid, truth, ode, strict=True)])

rng = np.random.default_rng(11)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 10, 29)]), dtype=torch.float32)
obs = odes.observe(odes.two_species, times, torch.tensor([2.0, 0.5]), 0.02, rng)
start = torch.tensor([[0.2, 3.0]])
grid = torch.linspace(0, 50, 101)
mass = {}
for name, model in (("field", odes.Field), ("flux", odes.Flux)):
    torch.manual_seed(0)
    m = model()
    odes.fit(m, times, obs, 0.25, steps=800)
    with torch.no_grad():
        mass[name] = odes.integrate(m, start, grid, 0.25)[:, 0].sum(-1)
write("mass.csv", ["t", "field", "flux", "truth"],
      [[round(float(g), 2), round(float(a), 4), round(float(b), 4), 3.2]
       for g, a, b in zip(grid, mass["field"], mass["flux"], strict=True)])
