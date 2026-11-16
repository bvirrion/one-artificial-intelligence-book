import torch
from lab.diffusion import ddim_grid
from s01_baseline import S, trained
from s03_ddim import ddim


def draw(model, eta, noise_seed, threads=1):
    torch.set_num_threads(threads)
    x = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    g = torch.Generator().manual_seed(noise_seed)
    return ddim(model, x, ddim_grid(S.T, 50), g, eta)


if __name__ == "__main__":
    model = trained()
    for eta in (0.0, 1.0):
        a, b, c = draw(model, eta, 2), draw(model, eta, 3), draw(model, eta, 2, threads=4)
        gap = float((a - b).abs().max())
        print(f"eta {eta:.0f}: same start, other noise: largest gap {gap:.2e};"
              f" four threads: {float((a - c).abs().max()):.2e}")
