import torch
from lab import privacy_attacks as pa

candidates = pa.population()[:2000]  # the first 1,000 are the target's members
model, tok = pa.finetune_records(epochs=16)
target = pa.seq_losses(model, tok, candidates).log()
shadow, inside = [], []
for k in range(8):  # each shadow trains on half the candidates, with the target's recipe
    m, _ = pa.finetune_records(f"shadow-{k}", epochs=16)
    shadow.append(pa.seq_losses(m, tok, candidates).log())
    trained_on = torch.tensor(pa.split_members(f"shadow-{k}"))
    inside.append(torch.isin(torch.arange(2000), trained_on))
shadow, inside = torch.stack(shadow), torch.stack(inside)
print(f"shadows that trained on each candidate: {sorted(set(inside.sum(0).tolist()))} of 8")
out_mean = (shadow * ~inside).sum(0) / (~inside).sum(0)  # mean log-loss of shadows without it
attacks = {"loss": -target, "out-shadows' mean": out_mean - target,
           "likelihood ratio": pa.lira(target, shadow, inside)}
print("attack                  AUC   TPR at 1% FPR   TPR at 0.1% FPR")
for name, s in attacks.items():
    a, b = s[:1000], s[1000:]
    print(f"{name:<18} {pa.auc(a, b):>8.3f} {pa.tpr_at_fpr(a, b, 0.01):>15.1%}"
          f" {pa.tpr_at_fpr(a, b, 0.001):>17.1%}")
