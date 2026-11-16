"""Exercise 6: the passing field rendered from above through grids rebuilt at four density
thresholds from 0.1 to 512: the share of cells kept, the samples evaluated, and the PSNR."""
import _load  # noqa: F401
import torch
from roomnerf import Grid, all_rays, held_out, march, psnr, render, trained, views

model = trained(high=20, grid=True, steps=15000)
cam = held_out()["above"][0]
truth = views([cam])[0]
o, d, _ = all_rays([cam])
for threshold in (0.1, 0.5, 2.0, 8.0, 32.0, 128.0, 512.0):
    grid = Grid()
    kept = grid.update(model, torch.Generator().manual_seed(0), threshold)
    with torch.no_grad():
        _, _, evaluated = march(model, o, d, grid=grid, stratified=False)
    print(f"threshold {threshold:>6}: {kept:5.1%} of cells, {evaluated:5.1%} of samples evaluated, "
          f"{psnr(render(model, cam, grid), truth):.1f} dB")
