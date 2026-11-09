"""Exercise 6: the same uint8 traps in a tensor."""
import torch

a = torch.tensor([10, 200, 100], dtype=torch.uint8)
b = torch.tensor([20, 190, 100], dtype=torch.uint8)
print("a - b", (a - b).tolist())
print("(a - b).dtype", (a - b).dtype)
print("a.sum()", a.sum().item(), a.sum().dtype)
print("a / 2", (a / 2).tolist(), (a / 2).dtype)
try:
    a.mean()
except RuntimeError as err:
    print("a.mean():", str(err)[:60])
print("a.float().mean()", a.float().mean().item())
