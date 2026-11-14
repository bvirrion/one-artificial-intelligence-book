from lab.privacy_attacks import auc, finetune_records, population, seq_losses, tpr_at_fpr

lines = population()
members, outsiders = lines[:1000], lines[1000:2000]
print("epochs     AUC   members flagged at 1 false positive in 1,000   ... at 10 in 1,000")
for epochs in (1, 2, 4):  # the light fine-tunes, whose average says "near chance"
    model, tok = finetune_records(epochs=epochs)
    a, b = -seq_losses(model, tok, members), -seq_losses(model, tok, outsiders)
    print(f"{epochs:>6} {auc(a, b):>7.3f} {tpr_at_fpr(a, b, 0.001) * 1000:>32.0f}"
          f" {tpr_at_fpr(a, b, 0.01) * 1000:>24.0f}")
cut = sorted(b.tolist())[-2]  # after 4 epochs: one non-member scores above it
for i in a.argsort(descending=True)[:3].tolist():
    print(f"  flagged: {members[i]!r} (score {a[i]:.3f}; cut {cut:.3f})")
