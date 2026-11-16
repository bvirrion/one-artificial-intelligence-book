import torch
from lab.diffusion import ddim_invert, ddim_sample, guided
from s01_partial import SCENES, SCHEDULE, captions_to_context, stored, trained

SOME = 32  # scenes inverted


def invert_and_rebuild(steps, scale=1.0):
    """DDIM inversion of real scenes to step 100 under their captions, then DDIM back from
    the inverted noise: the same model and scale both ways. -> (noise, rebuilt images)."""
    def make():
        net = trained() if scale == 1.0 else guided(trained(), scale)
        x0, cond = SCENES.images[:SOME] * 2 - 1, captions_to_context(SCENES.captions[:SOME])
        noise = ddim_invert(net, SCHEDULE, x0, steps=steps, cond=cond, target="v")
        x = ddim_sample(net, SCHEDULE, x0.shape, None, steps=steps, cond=cond, target="v",
                        x_T=noise)
        return torch.stack([noise, ((x + 1) / 2).clamp(0, 1)])
    return stored(("invert", steps, scale), make)


def error(rebuilt):
    return float((rebuilt - SCENES.images[:SOME]).abs().mean())


if __name__ == "__main__":
    for steps in (10, 25, 50, 100):
        noise, rebuilt = invert_and_rebuild(steps)
        print(f"{steps:3} steps: rebuilt with mean error {error(rebuilt):.4f};"
              f" inverted noise mean {noise.mean():+.3f}, std {noise.std():.3f}")
