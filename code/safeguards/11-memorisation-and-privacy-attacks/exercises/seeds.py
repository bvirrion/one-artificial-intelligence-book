"""Exercise 2: the loss attack on the 16-epoch target trained with three seeds."""
from lab.privacy_attacks import auc, finetune_records, population, seq_losses, tpr_at_fpr

lines = population()
for seed in (1, 2, 3):
    model, tok = finetune_records(epochs=16, seed=seed)
    a, b = -seq_losses(model, tok, lines[:1000]), -seq_losses(model, tok, lines[1000:2000])
    print(f"seed {seed}: AUC {auc(a, b):.3f}, TPR at 1% {tpr_at_fpr(a, b, 0.01):.1%},"
          f" at 0.1% {tpr_at_fpr(a, b, 0.001):.1%}")
