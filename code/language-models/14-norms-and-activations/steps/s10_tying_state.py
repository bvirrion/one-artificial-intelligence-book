import torch
import torch.nn.functional as F
from lab.base_model import SMALL
from lab.gpt import GPT
from lab.modern import tie_head

torch.manual_seed(1)
tied = tie_head(GPT(SMALL))
state = tied.state_dict()
print(f"state_dict holds both names: {'token.weight' in state and 'head.weight' in state}; "
      f"same storage: {state['token.weight'].data_ptr() == state['head.weight'].data_ptr()}")
reloaded = GPT(SMALL)
reloaded.load_state_dict(state)  # into a fresh, untied model
print(f"reloaded: one tensor {reloaded.head.weight is reloaded.token.weight}; "
      f"parameters {sum(p.numel() for p in tied.parameters()):,} and {sum(p.numel() for p in reloaded.parameters()):,}")
g = torch.Generator().manual_seed(0)
data = torch.randint(SMALL.vocab_size, (8, 33), generator=g)
for name, model in (("tied", tied), ("reloaded", reloaded)):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(20):
        loss = F.cross_entropy(model(data[:, :-1]).flatten(0, 1), data[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    gap = (model.head.weight - model.token.weight).abs().max().item()
    print(f"{name:8s} loss at step 1 {losses[0]:.4f}, step 20 {losses[-1]:.4f}; head and table differ by {gap:.4f}")
