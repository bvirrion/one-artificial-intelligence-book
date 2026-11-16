from pathlib import Path

import torch
from lab.diffusion import ddim_sample, guided
from lab.gentrain import diffusion_objective, train_steps
from s02_data import TRAIN, stored
from s03_first_stage import decode, encode
from s04_denoiser import LatentTextToImage, captions_to_context
from s05_planted import rescaled  # chapter 18, on the path through chapter 21

SCHEDULE, STEPS = rescaled(100), 10_000
FILES = [Path(__file__), Path(__file__).with_name("s04_denoiser.py")]


def trained(steps=STEPS, p_uncond=0.1):
    """The EMA of the latent text-to-image model, trained once and cached."""
    model = LatentTextToImage()

    def make():
        data = (encode(TRAIN.images), captions_to_context(TRAIN.captions))
        loss = diffusion_objective(SCHEDULE, target="v", p_uncond=p_uncond)
        out = train_steps(model, loss, data, steps, batch=64, lr=2e-4, ema_decay=0.999)
        return {"model": out["ema"].model.state_dict(), "losses": out["losses"]}

    saved = stored(("text-to-image", steps, p_uncond), make, *FILES)
    model.load_state_dict(saved["model"])
    return model.eval(), saved["losses"]


def generate(model, captions, scale=3.0, steps=25, seed=0):
    """Images in [0, 1] for the captions: guided DDIM in latent space, then the decoder."""
    g = torch.Generator().manual_seed(seed)
    z = ddim_sample(guided(model, scale), SCHEDULE, (len(captions), 4, 8, 8), g, steps=steps,
                    cond=captions_to_context(captions), target="v")
    return decode(z)


if __name__ == "__main__":
    model, losses = trained()
    print("loss, mean of each 2,000 steps:",
          " ".join(f"{sum(losses[i:i + 2000]) / 2000:.3f}" for i in range(0, STEPS, 2000)))
