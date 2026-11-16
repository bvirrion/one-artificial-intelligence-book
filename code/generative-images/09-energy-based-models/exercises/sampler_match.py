"""Weekend problem: when do a model's own chains sample its own density? For the CD-10 and the
short-run model: chains of 20 to 2,000 steps from noise at two step sizes, compared with exact
draws from the model's density (a 241 x 241 grid) and with the ring."""
import _path  # noqa: F401
import torch
from lab.genmetrics import sliced_wasserstein
from lab.toy2d import modes_covered
from s01_energy import grid
from s03_langevin import RING, langevin
from s05_mh import mala
from s06_cd import contrastive, model_score, train
from s09_short_run import short_run

pts, area = grid(6.0, 241)
g = torch.Generator().manual_seed(5)
data = RING.sample(4000, g)
for name, energy in (("CD-10", train(contrastive)), ("short-run", train(short_run()))):
    with torch.no_grad():
        p = torch.softmax(-energy(pts), 0)
        exact, again = (pts[torch.multinomial(p, 4000, replacement=True, generator=g)]
                        + area ** 0.5 * (torch.rand(4000, 2, generator=g) - 0.5) for _ in range(2))
        gap = energy(exact).mean() - energy(data).mean()
    print(f"{name}: exact model draws vs ring {sliced_wasserstein(exact, data, g):.3f}, vs more"
          f" exact draws {sliced_wasserstein(exact, again, g):.3f}; E(draws) - E(data) {gap:.2f}")
    print(f"  exact draws per cluster {modes_covered(exact, RING)['counts']}")
    start = 6 * torch.rand(4000, 2, generator=g) - 3
    for step in (0.005, 0.0025):
        rate = mala(lambda x, e=energy: -e(x), model_score(energy), start, step, 20, g)[1]
        line = []
        for n_steps in (20, 200, 2000):
            x = langevin(model_score(energy), start, step, n_steps, g)
            near, far = sliced_wasserstein(x, exact, g), sliced_wasserstein(x, data, g)
            line.append(f"{near:.3f}/{far:.3f}")
        print(f"  step {step:.4f} (MALA acceptance {rate:.2f}): to model/to ring after 20, 200,"
              f" 2,000 steps: {'  '.join(line)}")
        print(f"    after 2,000 steps, per cluster {modes_covered(x, RING)['counts']}")
