import sys
from pathlib import Path

import torch
from lab.denoisers import take
from lab.diffusion import ddpm_sample, diffusion_loss, guided
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint
from lab.scenes import BACKGROUND, grade, make_scenes
from s01_layout import layouts
from s02_control import Controlled
from s02_text_model import captions_to_context  # chapter 21
from s04_train import SCHEDULE, trained  # chapter 21

FILES = [ROOT / "code/lab" / f for f in ("diffusion.py", "denoisers.py", "scenes.py")]
TRAIN, SAVE = make_scenes(500, seed=11), (100, 500, 1500)  # a small control data set


def fit(model, steps=SAVE[-1], lr=1e-4):
    """AdamW on the trainable weights; returns their state at each step in SAVE."""
    params = [p for p in model.parameters() if p.requires_grad]
    g, opt, saved = torch.Generator().manual_seed(0), torch.optim.AdamW(params, lr=lr), {}
    x0, maps, cond = TRAIN.images * 2 - 1, layouts(TRAIN), captions_to_context(TRAIN.captions)
    for step in range(1, steps + 1):
        i = torch.randint(len(x0), (32,), generator=g)
        model.layout = maps[i]
        loss = diffusion_loss(model, SCHEDULE, x0[i], g, cond=take(cond, i), target="v",
                              p_uncond=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in SAVE:
            saved[step] = {k: v.clone() for k, v in model.state_dict().items()}
    return saved


def trained_at(name, make, step):
    """make() builds the model; trained once (cached), returned as it was after step steps."""
    model = make()
    here = [Path(__file__).parent / f for f in ("s01_layout.py", "s02_control.py")]
    stem = f"gi22-{name}-" + fingerprint(*FILES, *here, (repr(model), SAVE))
    if sys.argv[1:3] == ["--train", name]:
        atomic_save(fit(model), Path(sys.argv[3]) / f"{stem}.pt")
    script = Path(sys.argv[0]).resolve()  # this file, or s05 for the naive model
    command = [sys.executable, str(script), "--train", name, str(cache_dir())]
    saved = torch.load(cached_run(stem, command, (".pt",)) / f"{stem}.pt", weights_only=True)
    model.load_state_dict(saved[step])
    model.key = f"{stem}-{step}"  # names the samples evaluate caches
    return model.eval()


def controlled(zero=True, step=SAVE[-1]):
    return trained_at("zero" if zero else "random", lambda: Controlled(trained(), zero), step)


def evaluate(model, n=64, scale=3.0, strength=1.0):
    """Samples for n test layouts and captions -> (map agreement, pass rate, images). The
    agreement is the IoU of the pixels the map covers and those unlike the background."""
    test = make_scenes(n, seed=12)
    model.layout, model.strength = layouts(test), strength
    key = fingerprint(*FILES, (model.key, n, scale, strength))
    path = cache_dir() / f"gi22-eval-{key}.pt"
    if not path.exists():
        x = ddpm_sample(guided(model, scale), SCHEDULE, (n, 3, 32, 32),
                        torch.Generator().manual_seed(0),
                        cond=captions_to_context(test.captions), target="v")
        atomic_save(x, path)
    x = torch.load(path, weights_only=True)
    images = ((x + 1) / 2).clamp(0, 1)
    drawn = (images - torch.tensor(BACKGROUND).view(1, 3, 1, 1)).norm(dim=1) > 0.25
    wanted = model.layout[:, 0] == 0
    iou = (drawn & wanted).sum((1, 2)) / (drawn | wanted).sum((1, 2)).clamp(min=1)
    return float(iou.mean()), grade(images, test.captions)["all"], images


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    controlled(sys.argv[2] == "zero")
elif __name__ == "__main__":
    for zero in (True, False):
        for step in (0, *SAVE):
            model = controlled(zero, step) if step else Controlled(trained(), zero)
            model.key = getattr(model, "key", f"untrained-{zero}")
            iou, passed, _ = evaluate(model)
            print(f"joins {'at zero' if zero else 'random '}, step {step:5}:"
                  f" map agreement {iou:.3f}, caption pass rate {passed:.3f}")
