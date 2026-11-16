"""The reshape a temporal layer needs: each patch position's history becomes a sequence."""
import torch

B, F, N, d = 2, 8, 16, 4  # clips, frames, patches per frame, width
h = torch.arange(B * F * N * d, dtype=torch.float32).view(B * F, N, d)  # one frame per row
x = h.view(B, F, N, d).transpose(1, 2).reshape(B * N, F, d)  # one patch position per row
print("spatial layout", tuple(h.shape), "-> temporal layout", tuple(x.shape))

b, n = 1, 5
same = all(torch.equal(x[b * N + n, f], h[b * F + f, n]) for f in range(F))
print(f"row {b * N + n} of the temporal layout is patch {n} of clip {b}, frames 0 to {F - 1}:",
      same)
back = x.view(B, N, F, d).transpose(1, 2).reshape(B * F, N, d)
print("and back to the spatial layout:", torch.equal(back, h))
