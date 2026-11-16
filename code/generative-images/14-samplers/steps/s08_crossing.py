import torch
from lab.diffusion import ddim_grid
from lab.genmetrics import fid_from_features, sliced_wasserstein
from s01_baseline import RING, S, trained
from s03_ddim import ddim
from s05_euler_heun import karras_grid, solve
from s07_digits import TRAIN, digit_models


def run(name, model, x, calls):
    g = torch.Generator().manual_seed(2)
    if name == "respaced ancestral":
        return ddim(model, x, ddim_grid(S.T, calls), g, eta=1.0)
    if name == "DDIM":
        return ddim(model, x, ddim_grid(S.T, calls), g)
    if name == "Euler, rho 7":
        return solve(model, x, karras_grid(calls))
    return solve(model, x, karras_grid((calls + 1) // 2), heun=True)


SAMPLERS = ("respaced ancestral", "DDIM", "Euler, rho 7", "Heun, rho 7")
if __name__ == "__main__":
    ring, (digits, clf) = trained(), digit_models()
    truth = RING.sample(4000, torch.Generator().manual_seed(99))
    for calls in (11, 101):
        for name in SAMPLERS:
            g = torch.Generator().manual_seed(1)
            a = run(name, ring, torch.randn(4000, 2, generator=g), calls)
            b = run(name, digits, torch.randn(700, 64, generator=g), calls)
            sw = sliced_wasserstein(a, truth, torch.Generator().manual_seed(7))
            with torch.no_grad():
                fd = fid_from_features(clf[:2](TRAIN[:700]), clf[:2](b))
            print(f"{calls:3d} calls, {name:18s}: ring SW {sw:.3f}, digits Frechet {fd:6.2f}")
