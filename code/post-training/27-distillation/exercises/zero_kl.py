"""Exercise 3: the KL divergence from p = (1, 0) to q = (1/2, 1/2), as the formula reads and with 0 log 0 = 0."""
import torch
from lab.distill import soft_kl

p = torch.tensor([1.0, 0.0])
q = torch.tensor([0.5, 0.5])
print("formula:", (p * (p.log() - q.log())).sum().item())
print("0 log 0 = 0:", torch.where(p > 0, p * (p.log() - q.log()), torch.zeros(())).sum().item())
print("soft_kl on logits (0, -inf) and (0, 0):", soft_kl(torch.tensor([[0.0, 0.0]]),
                                                          torch.tensor([[0.0, float("-inf")]])).item())
print("ln 2:", torch.tensor(2.0).log().item())
