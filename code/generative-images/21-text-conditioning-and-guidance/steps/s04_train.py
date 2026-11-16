import sys
from pathlib import Path

import torch
from lab.diffusion import ddpm_sample, guided
from lab.gentrain import diffusion_objective, train_steps
from lab.runcache import ROOT, atomic_save, cache_dir, cached_run, fingerprint
from lab.scenes import grade, make_scenes
from s02_text_model import TextToImage, captions_to_context
from s05_planted import rescaled  # chapter 18

LAB = [ROOT / "code/lab" / f
       for f in ("diffusion.py", "denoisers.py", "gentrain.py", "scenes.py")]
SCHEDULE, STEPS = rescaled(100), 6000


def trained(name="text", p_uncond=0.1):
    """A TextToImage model on 20,000 captioned scenes; a share p_uncond of the captions is
    dropped at random during training. Trained once and cached."""
    model = TextToImage()
    stem = f"gi21-{name}-" + fingerprint(*LAB, Path(__file__).parent / "s02_text_model.py",
                                         (repr(model), p_uncond, STEPS))
    if sys.argv[1:3] == ["--train", name]:
        scenes = make_scenes(20000, seed=1)
        data = (scenes.images * 2 - 1, captions_to_context(scenes.captions))
        loss = diffusion_objective(SCHEDULE, target="v", p_uncond=p_uncond)
        out = train_steps(model, loss, data, STEPS, batch=32, lr=2e-4, ema_decay=0.999)
        atomic_save({"model": out["ema"].model.state_dict(), "losses": out["losses"]},
                    Path(sys.argv[3]) / f"{stem}.pt")
    command = [sys.executable, __file__, "--train", name, str(cache_dir())]
    saved = torch.load(cached_run(stem, command, (".pt",)) / f"{stem}.pt", weights_only=True)
    model.load_state_dict(saved["model"])
    return model.eval()


def sample(model, captions, scale=1.0, seed=0):
    """One image in [0, 1] per caption, DDPM over the 100 steps, guided at the given scale."""
    g = torch.Generator().manual_seed(seed)
    net = model if scale == 1.0 else guided(model, scale)
    x = ddpm_sample(net, SCHEDULE, (len(captions), 3, 32, 32), g,
                    cond=captions_to_context(captions), target="v")
    return ((x + 1) / 2).clamp(0, 1)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    trained(sys.argv[2], 0.0 if sys.argv[2] == "text-no-dropout" else 0.1)
elif __name__ == "__main__":
    model, test = trained(), make_scenes(200, seed=2)
    samples = sample(model, test.captions)
    for name, images in (("test scenes", test.images), ("samples", samples)):
        scores = grade(images, test.captions)
        print(f"{name:11}: " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
