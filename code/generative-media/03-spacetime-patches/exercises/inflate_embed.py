"""Exercise 4: a tubelet embedding initialised from a 2D patch embedding, two ways (ViViT)."""
import torch
from lab.spacetime import TubeletEmbed
from torch import nn

torch.manual_seed(0)
image = nn.Conv2d(3, 64, 4, stride=4)  # an image model's patch embedding
inflated, central = TubeletEmbed(3, 64, t=2, p=4), TubeletEmbed(3, 64, t=2, p=4)
with torch.no_grad():
    inflated.proj.weight.copy_(image.weight[:, :, None].repeat(1, 1, 2, 1, 1) / 2)
    central.proj.weight.zero_()
    central.proj.weight[:, :, 0] = image.weight  # frame 0 of the kernel as the central one
    for e in (inflated, central):
        e.proj.bias.copy_(image.bias)
    frame = torch.randn(1, 3, 16, 16)
    still = frame[:, None].repeat(1, 2, 1, 1, 1)  # two identical frames
    moving = torch.stack([frame, frame.roll(2, dims=-1)], dim=1)
    target = image(frame).flatten(2).transpose(1, 2)
    target2 = image(moving[:, 1]).flatten(2).transpose(1, 2)
    for name, e in (("inflation", inflated), ("central frame", central)):
        a, b = e(still), e(moving)
        print(f"{name:>13}: still clip vs image model {(a - target).abs().max():.1e}; moving clip "
              f"vs frame 0 {(b - target).abs().max():.2f}, vs mean of frames "
              f"{(b - (target + target2) / 2).abs().max():.1e}")
