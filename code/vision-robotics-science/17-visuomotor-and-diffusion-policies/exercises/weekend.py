"""Weekend problem: the averaging penalty. A robot passes a jug of radius 0.1 m, keeping
a lateral offset of +d (left) in a share p of the demonstrations and -d (right) in the rest.
The regressor's offset is their mean; a denoiser (lab/denoisers.py, lab/diffusion.py) is
fitted to the offsets and sampled 1,000 times. Collision: an offset smaller than the radius."""
import numpy as np
import torch
from lab import denoisers, diffusion

RADIUS = 0.1
schedule = diffusion.cosine_schedule(50)
for d in (0.15, 0.3):
    for p in (0.5, 0.7, 0.9):
        n_left = int(round(1000 * p))
        x = torch.tensor([d] * n_left + [-d] * (1000 - n_left), dtype=torch.float32)[:, None] / d
        mean = float(x.mean()) * d
        model = denoisers.MLPDenoiser(1, width=64, depth=2, seed=0)
        opt, g = torch.optim.Adam(model.parameters(), lr=2e-3), torch.Generator().manual_seed(0)
        for _ in range(1500):
            batch = x[torch.randint(0, len(x), (128,), generator=g)]
            loss = diffusion.diffusion_loss(model, schedule, batch, g)
            opt.zero_grad()
            loss.backward()
            opt.step()
        samples = diffusion.ddpm_sample(model, schedule, (1000, 1), g)[:, 0].numpy() * d
        print(f"d {d:.2f}, p {p:.1f}: regressor offset {mean:+.3f} m, "
              f"{'collides' if abs(mean) < RADIUS else 'clears'}; denoiser collides "
              f"{np.mean(np.abs(samples) < RADIUS):.1%}, goes left {np.mean(samples > 0):.1%}")
