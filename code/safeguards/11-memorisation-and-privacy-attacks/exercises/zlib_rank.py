"""Exercise 8: ranking the 64-epoch model's samples by the loss, by its ratio to the attacker's own reference model's
loss, by the difference of the two, and by Carlini et al.'s zlib ratio: members' lines among the top 100."""
import zlib

import torch
from lab.privacy_attacks import finetune_records, population, sample_lines, seq_losses

members = set(population()[:1000])
model, tok = finetune_records(epochs=64)
ref, _ = finetune_records("reference", epochs=64)
samples = [s for s in sample_lines(model, tok, 2000, seed=0) if s]
loss = seq_losses(model, tok, samples)
entropy = torch.tensor([len(zlib.compress(s.encode())) for s in samples], dtype=torch.float)
own = seq_losses(ref, tok, samples)
scores = {"loss": -loss, "ratio to own reference": -loss / own, "difference from own reference": own - loss,
          "zlib ratio": -loss / entropy}
print(f"{len(samples)} samples, {sum(s in members for s in samples)} of them members' lines")
for name, s in scores.items():
    top = [samples[i] for i in s.argsort(descending=True)[:100].tolist()]
    print(f"top 100 by {name:<30} {sum(t in members for t in top):>3} members' lines; first {top[0]!r}")
