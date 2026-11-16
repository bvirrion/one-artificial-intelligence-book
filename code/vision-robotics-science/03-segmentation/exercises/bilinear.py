"""Exercise 4: bilinear upsampling of a 2 x 2 grid by 2, by hand and by PyTorch."""
import torch
import torch.nn.functional as F

g = torch.tensor([[0.0, 4.0], [8.0, 12.0]])
out = F.interpolate(g[None, None], scale_factor=2, mode="bilinear", align_corners=False)[0, 0]
print(out.numpy())
# output pixel centre x = 0.5 maps to input x = (0.5) / 2 - 0.5 = -0.25, clamped to 0
# output pixel 1: input 0.25, so 0.75 of cell 0 and 0.25 of cell 1
row0 = [0.0, 0.75 * 0 + 0.25 * 4, 0.25 * 0 + 0.75 * 4, 4.0]
print("first row by hand:", row0)
