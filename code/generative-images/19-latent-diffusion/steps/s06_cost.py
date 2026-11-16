import time

import torch
from lab.diffusion import diffusion_loss
from lab.genzoo import fashion_vae
from s02_first_stage import BETA
from s04_images import network as pixel_network  # chapter 18
from s04_unscaled import SHAPE, T, network, rescaled
from torch.utils.flop_counter import FlopCounterMode


def step_cost(model, shape, repeats=20, batch=32):
    """Floating-point operations of one training step (forward and backward), and its
    seconds on this machine, averaged over `repeats` steps."""
    x, g = torch.randn(batch, *shape), torch.Generator().manual_seed(0)
    opt, s = torch.optim.AdamW(model.parameters()), rescaled(T)
    with FlopCounterMode(display=False) as counter:
        diffusion_loss(model, s, x, g, target="v").backward()
    start = time.perf_counter()
    for _ in range(repeats):
        loss = diffusion_loss(model, s, x, g, target="v")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return counter.get_total_flops(), (time.perf_counter() - start) / repeats


if __name__ == "__main__":
    pixel_flops, pixel_s = step_cost(pixel_network(), (1, 28, 28))
    latent_flops, latent_s = step_cost(network(), SHAPE)
    print(f"pixel U-Net : {pixel_flops / 1e9:5.2f} GFLOP, {pixel_s:.3f} s per step of 32")
    print(f"latent U-Net: {latent_flops / 1e9:5.2f} GFLOP, {latent_s:.3f} s per step of 32")
    print(f"ratio: {pixel_flops / latent_flops:.1f} in operations,"
          f" {pixel_s / latent_s:.1f} in time")
    with FlopCounterMode(display=False) as counter:
        vae = fashion_vae(BETA)
        vae.decode(vae.encode(torch.rand(32, 1, 28, 28))[0])
    flops = counter.get_total_flops()
    print(f"first stage, encode and decode 32 images: {flops / 1e9:.3f} GFLOP")
