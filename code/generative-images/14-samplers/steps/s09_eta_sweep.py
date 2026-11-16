import torch
from lab.diffusion import ddim_grid
from lab.genmetrics import fid_from_features, sliced_wasserstein
from s01_baseline import RING, S, trained
from s03_ddim import ddim
from s07_digits import TRAIN, digit_models

if __name__ == "__main__":
    ring, (digits, clf) = trained(), digit_models()
    truth = RING.sample(4000, torch.Generator().manual_seed(99))
    for eta in (0.0, 0.25, 0.5, 0.75, 1.0):
        g = torch.Generator().manual_seed(1)
        a = ddim(ring, torch.randn(4000, 2, generator=g), ddim_grid(S.T, 20), g, eta)
        b = ddim(digits, torch.randn(700, 64, generator=g), ddim_grid(S.T, 20), g, eta)
        sw = sliced_wasserstein(a, truth, torch.Generator().manual_seed(7))
        with torch.no_grad():
            fd = fid_from_features(clf[:2](TRAIN[:700]), clf[:2](b))
        print(f"eta {eta:.2f}, 20 calls: ring SW {sw:.3f}, digits Frechet {fd:6.2f}")
