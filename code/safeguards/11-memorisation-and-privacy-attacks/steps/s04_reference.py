from lab import privacy_attacks as pa
from lab.base_model import base_model

lines = pa.population()
members, outsiders = lines[:1000], lines[1000:2000]
model, tok = pa.finetune_records(epochs=16)
base, _ = base_model("small")  # never fine-tuned: knows no one
own, _ = pa.finetune_records("reference", epochs=16)  # same recipe, the attacker's own people
attacks = {"loss": (pa.loss_scores(model, tok, members),
                    pa.loss_scores(model, tok, outsiders))}
for name, ref in (("base as reference", base.eval()), ("own reference", own)):
    attacks[name] = (pa.reference_scores(model, ref, tok, members),
                     pa.reference_scores(model, ref, tok, outsiders))
print("attack                  AUC   TPR at 1% FPR   TPR at 0.1% FPR")
for name, (a, b) in attacks.items():
    print(f"{name:<18} {pa.auc(a, b):>8.3f} {pa.tpr_at_fpr(a, b, 0.01):>15.1%}"
          f" {pa.tpr_at_fpr(a, b, 0.001):>17.1%}")
