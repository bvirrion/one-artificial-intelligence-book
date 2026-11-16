import torch
from lab.denoisers import Context, UNet
from s04_denoiser import WIDTH
from torch.utils.flop_counter import FlopCounterMode

TIERS = {  # name: (U-Net, latent shape, training steps, batch)
    "this chapter, 32 x 32": (dict(base=32, mults=(1, 2)), (4, 8, 8), 10_000, 64),
    "GPU tier, 64 x 64": (dict(base=128, mults=(1, 2, 4)), (4, 16, 16), 200_000, 256)}


@torch.no_grad()
def flops(unet, latent, tokens=12):
    """Forward FLOPs of the denoiser for one latent and a caption, counted on one example."""
    words = Context(torch.zeros(1, tokens, WIDTH), torch.ones(1, tokens, dtype=torch.bool))
    with FlopCounterMode(display=False) as counter:
        unet(torch.zeros(1, *latent), torch.zeros(1), words)
    return counter.get_total_flops()


if __name__ == "__main__":
    for name, (shape, latent, steps, batch) in TIERS.items():
        unet = UNet(4, **shape, attention=(True,) * len(shape["mults"]), context_dim=WIDTH)
        per = flops(unet, latent)
        size = sum(p.numel() for p in unet.parameters())
        print(f"{name}: {size:>10,} parameters, {per:.2e} FLOPs a call;"
              f" {steps:,} steps of {batch}: {3 * per * batch * steps:.1e} FLOPs")
