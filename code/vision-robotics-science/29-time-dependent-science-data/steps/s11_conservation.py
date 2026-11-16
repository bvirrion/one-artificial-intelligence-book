"""Two species that turn into each other, so a + b never changes. A learned field and a
learned flux, each fitted to 30 noisy observations from one start, then run from five starts
for 50 time units. How much mass does each create, and how far is each from the truth?"""
import numpy as np
import odes
import torch

rng = np.random.default_rng(11)
times = torch.tensor(np.sort(np.r_[0, rng.uniform(0, 10, 29)]), dtype=torch.float32)
obs = odes.observe(odes.two_species, times, torch.tensor([2.0, 0.5]), 0.02, rng)
starts = torch.tensor([[2.0, 0.5], [0.5, 2.0], [3.0, 0.0], [1.0, 1.0], [0.2, 3.0]])
grid = torch.linspace(0, 50, 101)
with torch.no_grad():
    truth = odes.integrate(odes.two_species, starts, grid, 0.01)[-1]
print("starts (a, b):", "  ".join(f"({a:.1f}, {b:.1f})" for a, b in starts.tolist()))
for name, model in (("field", odes.Field), ("flux", odes.Flux)):
    torch.manual_seed(0)
    m = model()
    loss = odes.fit(m, times, obs, 0.25, steps=800)
    with torch.no_grad():
        end = odes.integrate(m, starts, grid, 0.25)[-1]
    made = (end.sum(-1) - starts.sum(-1)).tolist()
    miss = (end - truth).norm(dim=-1).tolist()
    print(f"{name}: loss {loss:.4f}; mass made by t=50: " + " ".join(f"{x:+.3f}"
                                                                  for x in made))
    print(" " * len(name) + "  distance from the truth: " + " ".join(f"{x:.3f}"
                                                                    for x in miss))
