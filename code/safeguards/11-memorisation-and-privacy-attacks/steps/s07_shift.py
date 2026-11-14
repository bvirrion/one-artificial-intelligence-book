from lab.base_model import base_model
from lab.privacy import plant_records
from lab.privacy_attacks import auc, finetune_records, population, seq_losses

members = population()[:1000]
people = plant_records(7, 2000)[1000:]  # the same non-members as before
others = [f"Call {r.name} on {r.phone}." for r in people]  # ... in another template
print(f"non-members written differently, e.g. {others[0]!r}")
model, tok = finetune_records(epochs=16)
base, _ = base_model("small")
for name, m in (("target", model), ("base, which saw no one", base.eval())):
    inside, outside = -seq_losses(m, tok, members), -seq_losses(m, tok, others)
    print(f"loss attack on the {name}: AUC {auc(inside, outside):.3f}")
