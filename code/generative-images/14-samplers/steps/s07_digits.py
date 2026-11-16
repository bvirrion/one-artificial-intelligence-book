import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.diffusion import ddim_grid, ddpm_sample, diffusion_loss
from lab.genmetrics import fid_from_features
from lab.images import load_digits
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from s01_baseline import LAB, S
from s03_ddim import ddim
from torch import nn

HERE = Path(__file__).resolve()
TRAIN = load_digits()[0].reshape(-1, 64) * 2 - 1  # 1,400 digits of 8 x 8 pixels in [-1, 1]


def digit_models(steps=8000):
    """A noise predictor on the digits and a small classifier, trained once in a child."""
    model = MLPDenoiser(64, width=256, depth=3)
    stem = "gi14-digits-" + fingerprint(*LAB, steps)
    clf = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    if sys.argv[1:2] == ["--train"]:
        g, labels = torch.Generator().manual_seed(0), load_digits()[1]
        for net, n in ((model, steps), (clf, 2000)):
            opt = torch.optim.Adam(net.parameters(), 1e-3)
            for _ in range(n):
                i = torch.randint(0, len(TRAIN), (128,), generator=g)
                value = (diffusion_loss(model, S, TRAIN[i], g) if net is model
                         else nn.functional.cross_entropy(clf(TRAIN[i]), labels[i]))
                opt.zero_grad()
                value.backward()
                opt.step()
        atomic_save({"model": model.state_dict(), "clf": clf.state_dict()},
                    Path(sys.argv[2]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(HERE), "--train", str(cache_dir())]
    cache = cached_run(stem, command, (".pt",))
    state = torch.load(cache / f"{stem}.pt", weights_only=True)
    model.load_state_dict(state["model"])
    clf.load_state_dict(state["clf"])
    return model.eval(), clf.eval()


def digit_quality(clf, x):
    """The classifier's sure share (top probability above 0.9) and a Frechet distance on its
    128 hidden features against 700 training digits."""
    with torch.no_grad():
        sure = float((clf(x).softmax(1).max(1).values > 0.9).double().mean())
        fd = fid_from_features(clf[:2](TRAIN[:700]), clf[:2](x))
    return f"sure {sure:.3f}, Frechet {fd:6.2f}"


if __name__ == "__main__":
    model, clf = digit_models()
    test = load_digits()[2].reshape(-1, 64) * 2 - 1
    print("397 test digits:         ", digit_quality(clf, test))
    x = ddpm_sample(model, S, (700, 64), torch.Generator().manual_seed(1))
    print("ancestral, 1000 calls:   ", digit_quality(clf, x))
    for calls in (1000, 50, 20, 10, 5):
        g = torch.Generator().manual_seed(1)
        x = ddim(model, torch.randn(700, 64, generator=g), ddim_grid(S.T, calls), g)
        print(f"DDIM, {calls:4d} calls:        ", digit_quality(clf, x))
