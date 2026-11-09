"""Exercise 3: a constant added to the learned reward, in the lab's loss, on clips of equal and unequal length."""
import torch
from lab.rl_preferences import pairwise_preference_loss

torch.manual_seed(0)
# per-step rewards of four pairs of 25-step clips
r_a, r_b = torch.randn(4, 25, dtype=torch.float64), torch.randn(4, 25, dtype=torch.float64)
prefer = torch.tensor([1.0, 0.0, 1.0, 0.5], dtype=torch.float64)
for c in (0.0, 0.5, 3.0):
    same = pairwise_preference_loss((r_a + c).sum(1), (r_b + c).sum(1), prefer).item()
    short = pairwise_preference_loss((r_a + c).sum(1), (r_b[:, :20] + c).sum(1), prefer).item()
    print(f"constant {c:3.1f}: loss on 25 against 25 steps {same:.4f}; on 25 against 20 steps {short:.4f}")
