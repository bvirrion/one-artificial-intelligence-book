"""Exercise 4: the likelihood-ratio attack with 2, 4, 8 and 16 shadows, variances pooled or per example."""
import torch
from lab.privacy_attacks import auc, finetune_records, lira, population, seq_losses, split_members, tpr_at_fpr

cand = population()[:2000]
model, tok = finetune_records(epochs=16)
target = seq_losses(model, tok, cand).log()
shadow = torch.stack([seq_losses(finetune_records(f"shadow-{k}", epochs=16)[0], tok, cand).log() for k in range(16)])
inside = torch.stack([torch.isin(torch.arange(2000), torch.tensor(split_members(f"shadow-{k}"))) for k in range(16)])
print("shadows   variance        AUC   TPR at 1%   TPR at 0.1%")
for n in (2, 4, 8, 16):
    for variance in ("global", "per-example"):
        s = lira(target, shadow[:n], inside[:n], variance)
        print(f"{n:>7}   {variance:<12} {auc(s[:1000], s[1000:]):>6.3f} {tpr_at_fpr(s[:1000], s[1000:], 0.01):>10.1%}"
              f" {tpr_at_fpr(s[:1000], s[1000:], 0.001):>12.1%}")
