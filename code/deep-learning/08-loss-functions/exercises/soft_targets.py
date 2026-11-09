"""With probabilities as targets, the lowest loss is the entropy of the target, not zero."""
import torch
from torch.nn import functional as F

target = torch.tensor([[0.7, 0.2, 0.1]])
entropy = -(target * target.log()).sum().item()
logits = torch.zeros(1, 3, requires_grad=True)
opt = torch.optim.SGD([logits], lr=1.0)
for _ in range(2000):
    loss = F.cross_entropy(logits, target)
    opt.zero_grad()
    loss.backward()
    opt.step()
print(f"lowest loss found {loss.item():.4f}, entropy of the target {entropy:.4f}")
print("probabilities reached", F.softmax(logits, dim=1).detach().numpy().round(3).tolist())
