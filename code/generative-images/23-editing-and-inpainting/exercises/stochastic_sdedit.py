"""SDEdit at strength 0.5 with the ancestral sampler, from four noise seeds."""
import _path  # noqa: F401
import torch
from lab.diffusion import ddpm_step, guided, q_sample
from s01_partial import SCENES, SCHEDULE, captions_to_context, regenerate, trained
from s02_sdedit import outside, recolour, scores

captions, target = recolour(SCENES)
keep, net, cond = outside(SCENES), guided(trained(), 3.0), captions_to_context(captions)
runs = []
for seed in range(4):
    g = torch.Generator().manual_seed(seed)
    x0 = SCENES.images * 2 - 1
    x = q_sample(SCHEDULE, x0, torch.full((64,), 50), torch.randn(x0.shape, generator=g))
    with torch.no_grad():
        for k in range(50, 0, -1):
            x = ddpm_step(net, SCHEDULE, x, k, g, cond, target="v")
    runs.append(((x + 1) / 2).clamp(0, 1))
    s = scores(runs[-1], captions, target, keep)
    print(f"seed {seed}: new colour {s[0]:.3f}, caption {s[1]:.3f}, change outside {s[2]:.3f}")
ddim = regenerate(SCENES.images, captions, 50)
spread = torch.stack(runs).std(0).mean()
apart = sum((r - ddim).abs().mean() for r in runs) / 4
print(f"spread between seeds {spread:.4f} per pixel; ancestral against DDIM {apart:.4f}")
