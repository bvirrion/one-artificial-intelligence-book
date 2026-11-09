"""Weight decay on the weight matrices only: two parameter groups for AdamW."""
import torch
from torch import nn

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 64), nn.LayerNorm(64), nn.ReLU(), nn.Linear(64, 10))
decay = [p for p in model.parameters() if p.dim() >= 2]
no_decay = [p for p in model.parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}], lr=1e-3)
for group in opt.param_groups:
    count = sum(p.numel() for p in group["params"])
    print(f"group with weight_decay {group['weight_decay']}: {len(group['params'])} tensors, {count} numbers")
total = sum(p.numel() for p in model.parameters())
print(f"all parameters: {total}; in some group: {sum(p.numel() for g in opt.param_groups for p in g['params'])}")
