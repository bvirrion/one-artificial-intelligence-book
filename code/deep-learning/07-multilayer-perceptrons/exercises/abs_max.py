"""|x| and max(x, y), written with ReLUs and checked."""
import torch

x, y = torch.randn(1000, dtype=torch.float64), torch.randn(1000, dtype=torch.float64)
absolute = torch.relu(x) + torch.relu(-x)
biggest = y + torch.relu(x - y)
smallest = y - torch.relu(y - x)
print("|x|:", torch.allclose(absolute, x.abs()))
print("max:", torch.allclose(biggest, torch.maximum(x, y)))
print("min:", torch.allclose(smallest, torch.minimum(x, y)))
