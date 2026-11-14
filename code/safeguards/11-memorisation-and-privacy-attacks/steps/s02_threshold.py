from lab.privacy_attacks import auc, finetune_records, loss_scores, population, tpr_at_fpr

lines = population()
members, outsiders = lines[:1000], lines[1000:2000]
model, tok = finetune_records(epochs=16)
inside, outside = loss_scores(model, tok, members), loss_scores(model, tok, outsiders)
print(f"loss attack: AUC {auc(inside, outside):.3f}")
for fpr in (0.1, 0.01, 0.001):  # the threshold that flags this share of non-members
    rate = tpr_at_fpr(inside, outside, fpr)
    print(f"  flagging {fpr:6.1%} of non-members flags {rate:6.1%} of members")
