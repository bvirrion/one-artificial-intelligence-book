"""Exercise 1: when T equals the vocabulary size, cross_entropy on (B, T, n_v) runs, and computes the wrong thing."""
import torch
import torch.nn.functional as F
from lab.gpt import GPT, GPTConfig

torch.manual_seed(0)
model = GPT(GPTConfig(16, d=32, heads=2, layers=1, block_size=16))
x = torch.randint(16, (4, 16), generator=torch.Generator().manual_seed(1))
y = torch.randint(16, (4, 16), generator=torch.Generator().manual_seed(2))
torch.nn.init.normal_(model.head.weight, std=1.0)
logits = model(x)
right = F.cross_entropy(logits.reshape(-1, 16), y.reshape(-1))
wrong = F.cross_entropy(logits, y)
print(f"logits {tuple(logits.shape)}, targets {tuple(y.shape)}")
print(f"flattened: {right.item():.4f}; passed as they are: {wrong.item():.4f}, and no error")
