"""The GPU tier, stated and estimated, not run: the same generator at HiFi-GAN V1's width, 512
channels, trained for the 2.5 million steps of HiFi-GAN's comparisons."""
import torch
from lab import vocoder
from s03_model import GAN_STEPS, STFT_STEPS

RATE = 33e9  # multiply-adds a second on one laptop thread: chapter 10, exercise 7
SAMPLES = 8 * vocoder.FRAMES * vocoder.HOP  # a batch: 8 crops of 64 frames


def size(channels):
    """(parameters, multiply-adds per output sample) of lab.vocoder.Generator at that width."""
    g, length, total = vocoder.Generator(channels=channels), 1, 0
    for module in g.modules():
        if isinstance(module, torch.nn.ConvTranspose1d):
            total += module.weight.numel() * length
            length *= module.stride[0]
        elif isinstance(module, torch.nn.Conv1d):
            total += module.weight.numel() * length
    return sum(p.numel() for p in g.parameters()), total / vocoder.HOP


for name, channels, steps in (("this chapter", 64, STFT_STEPS + GAN_STEPS),
                              ("GPU tier", 512, 2_500_000)):
    params, macs = size(channels)
    work = 3 * macs * SAMPLES * steps  # forward and backward, about three forward passes
    print(f"{name}: {channels} channels, {params / 1e6:.2f} M parameters, {macs:,.0f}"
          f" multiply-adds a sample")
    print(f"  {steps:,} steps = {work:.2e} multiply-adds = {work / RATE / 3600:,.1f} hours"
          f" of one thread, generator only")
