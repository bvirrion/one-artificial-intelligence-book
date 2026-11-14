from lab.privacy_attacks import auc, finetune_records, population, seq_losses, tpr_at_fpr

lines = population()
members, outsiders = lines[:1000], lines[1000:2000]
print("epochs   loss in   loss out     AUC   TPR at 1% FPR")
for epochs in (1, 2, 4, 8, 16, 32, 64):
    model, tok = finetune_records(epochs=epochs)
    inside, outside = seq_losses(model, tok, members), seq_losses(model, tok, outsiders)
    rate = tpr_at_fpr(-inside, -outside, 0.01)
    print(f"{epochs:>6} {inside.mean():>9.3f} {outside.mean():>10.3f}"
          f" {auc(-inside, -outside):>7.3f} {rate:>15.1%}")
