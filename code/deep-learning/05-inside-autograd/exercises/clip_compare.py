"""A hook that clamps each entry against clipping the whole gradient by its norm."""
import torch

g = torch.tensor([3.0, -4.0, 0.1])
clamp = g.clamp(-1.0, 1.0)
norm = g * min(1.0, 1.0 / g.norm().item())
cos = torch.nn.functional.cosine_similarity
print("gradient", g.tolist(), " norm", round(g.norm().item(), 3))
print("clamp", [round(v, 3) for v in clamp.tolist()], " cosine", round(cos(g, clamp, dim=0).item(), 4))
print("norm ", [round(v, 3) for v in norm.tolist()], " cosine", round(cos(g, norm, dim=0).item(), 4))
