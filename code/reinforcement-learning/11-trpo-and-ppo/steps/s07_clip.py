import torch

CLIP = 0.2
print("ratio   A = +1: objective  slope   A = -1: objective  slope")
for r in (0.6, 0.7, 0.85, 1.0, 1.15, 1.3, 1.4):  # not 0.8 or 1.2, where the slope is split
    row = f"{r:5.2f}"
    for adv in (1.0, -1.0):
        ratio = torch.tensor(r, requires_grad=True)
        objective = torch.min(ratio * adv, torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv)
        objective.backward()
        row += f"  {objective.item():17.2f}  {ratio.grad.item():5.1f}"
    print(row)
