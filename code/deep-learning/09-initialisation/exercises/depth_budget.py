"""The depth budget: how deep before the signal falls by 1000, predicted and measured on a ReLU stack."""
import math

import torch

print("  gain g   predicted depth   measured (mean of 5 seeds)")
for gain in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
    predicted = math.log(1000) / abs(math.log(gain))
    found = []
    for seed in range(5):
        torch.manual_seed(seed)
        h = torch.randn(1024, 256)
        first = h.pow(2).mean().sqrt().item()
        depth = 0
        while h.pow(2).mean().sqrt().item() > first / 1000 and depth < 400:
            weight = torch.randn(256, 256) * (2 ** 0.5 * gain / 256 ** 0.5)
            h = torch.relu(h @ weight.T)
            depth += 1
        found.append(depth)
    print(f"{gain:8.2f}   {predicted:15.1f}   {sum(found) / 5:10.1f}   {found}")
