"""Exercise 5: the attack with only shadows that never trained on the candidate (offline), against the full one, and
on the raw loss instead of its log."""
import torch
from lab.privacy_attacks import auc, finetune_records, lira, population, seq_losses, split_members, tpr_at_fpr

cand = population()[:2000]
model, tok = finetune_records(epochs=16)
target = seq_losses(model, tok, cand)
shadow = torch.stack([seq_losses(finetune_records(f"shadow-{k}", epochs=16)[0], tok, cand) for k in range(8)])
inside = torch.stack([torch.isin(torch.arange(2000), torch.tensor(split_members(f"shadow-{k}"))) for k in range(8)])
out = ~inside
mean = (shadow.log() * out).sum(0) / out.sum(0)
sd = (((shadow.log() - mean) ** 2 * out).sum() / out.sum()).sqrt()
attacks = {
    "full, log-loss": lira(target.log(), shadow.log(), inside),
    "full, raw loss": lira(target, shadow, inside),
    "offline, log-loss": (mean - target.log()) / sd,  # how far below the out-shadows' mean, in their deviations
}
for name, s in attacks.items():
    print(f"{name:<18} AUC {auc(s[:1000], s[1000:]):.3f}, TPR at 1% {tpr_at_fpr(s[:1000], s[1000:], 0.01):5.1%},"
          f" at 0.1% {tpr_at_fpr(s[:1000], s[1000:], 0.001):5.1%}")
