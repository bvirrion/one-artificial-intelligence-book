from pathlib import Path

import torch
from lab.scenes import grade
from lab.vae import ConvVAE, latent_scale, train_vae
from s02_data import TRAIN, VAL, stored

HERE = Path(__file__)


def first_stage():
    """A ConvVAE from 3 x 32 x 32 scenes to 4 x 8 x 8 latents, trained once and cached."""
    model = ConvVAE(3, latent_channels=4, width=32, halvings=2, likelihood="gaussian")

    def make():
        train_vae(model, TRAIN.images, 4000, batch=64, lr=1e-3)
        return model.state_dict()

    model.load_state_dict(stored("first-stage", make, HERE))
    return model.eval()


@torch.no_grad()
def encode(images, model=None):
    """Scaled latents: the posterior means times the latent scale factor, 1,000 at a time."""
    model = model or first_stage()
    return torch.cat([model.encode(x)[0] * SCALE for x in images.split(1000)])


@torch.no_grad()
def decode(z, model=None):
    """Images in [0, 1]: the decoder's expected image for each latent."""
    model = model or first_stage()
    return torch.cat([model.mean(model.decode(x / SCALE)) for x in z.split(1000)]).clamp(0, 1)


SCALE = stored("scale", lambda: latent_scale(first_stage(), TRAIN.images[:2000]), HERE)

if __name__ == "__main__":
    rebuilt = decode(encode(VAL.images))
    error = float(((rebuilt - VAL.images) ** 2).mean())
    print(f"latents {tuple(encode(VAL.images[:1]).shape[1:])}, scale factor {SCALE:.3f};"
          f" rebuild error {error:.4f}")
    print("validation scenes rebuilt:",
          ", ".join(f"{k} {v:.3f}" for k, v in grade(rebuilt, VAL.captions).items()))
