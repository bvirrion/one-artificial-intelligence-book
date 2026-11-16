import sys
from pathlib import Path

import torch
from lab.denoisers import MLPDenoiser
from lab.genmetrics import fid_from_features
from lab.images import load_digits
from lab.runcache import atomic_save, cache_dir, cached_run, fingerprint
from s04_cfm import LAB, cfm_loss
from s07_sample import sample
from torch import nn

HERE = Path(__file__).resolve()
TRAIN = load_digits()[0].reshape(-1, 64) * 2 - 1  # 1,400 digits of 8 x 8 pixels in [-1, 1]


def digit_models(steps=8000):
    """The same loss on the digits, and a small classifier to read the samples, cached."""
    model = MLPDenoiser(64, width=256, depth=3)
    clf = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    stem = "gi15-digits-" + fingerprint(*LAB, steps)
    if sys.argv[1:2] == ["--train"]:
        g, labels = torch.Generator().manual_seed(0), load_digits()[1]
        for net, n in ((model, steps), (clf, 2000)):
            opt = torch.optim.Adam(net.parameters(), 1e-3)
            for _ in range(n):
                i = torch.randint(0, len(TRAIN), (128,), generator=g)
                value = (cfm_loss(model, TRAIN[i], g) if net is model
                         else nn.functional.cross_entropy(clf(TRAIN[i]), labels[i]))
                opt.zero_grad()
                value.backward()
                opt.step()
        atomic_save({"model": model.state_dict(), "clf": clf.state_dict()},
                    Path(sys.argv[2]) / f"{stem}.pt")
        sys.exit()
    command = [sys.executable, str(HERE), "--train", str(cache_dir())]
    state = torch.load(cached_run(stem, command, (".pt",)) / f"{stem}.pt", weights_only=True)
    model.load_state_dict(state["model"])
    clf.load_state_dict(state["clf"])
    return model.eval(), clf.eval()


def digit_quality(clf, x):
    with torch.no_grad():
        sure = float((clf(x).softmax(1).max(1).values > 0.9).double().mean())
        fd = fid_from_features(clf[:2](TRAIN[:700]), clf[:2](x))
    return f"sure {sure:.3f}, Frechet {fd:6.2f}"


if __name__ == "__main__":
    model, clf = digit_models()
    print("397 test digits:  ", digit_quality(clf, load_digits()[2].reshape(-1, 64) * 2 - 1))
    noise = torch.randn(700, 64, generator=torch.Generator().manual_seed(1))
    for calls in (100, 20, 10, 5):
        print(f"Euler, {calls:3d} calls:", digit_quality(clf, sample(model, noise, calls)))
