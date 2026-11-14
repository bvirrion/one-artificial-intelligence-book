"""Exercise 7: extractable members by name, and members' whole lines among 2,000 samples, after 16, 32 and 64
epochs."""
from lab.privacy import plant_records
from lab.privacy_attacks import complete, finetune_records, population, sample_lines

records, lines = plant_records(7, 2000), population()
members = set(lines[:1000])
for epochs in (16, 32, 64):
    model, tok = finetune_records(epochs=epochs)
    named = complete(model, tok, [f"{r.name} can be reached at" for r in records[:1000]])
    right = sum(c.strip().rstrip(".") == r.phone for c, r in zip(named, records[:1000], strict=True))
    samples = sample_lines(model, tok, 2000, seed=0)
    print(f"{epochs:>2} epochs: {right:>3} of 1000 members extractable by name;"
          f" {sum(s in members for s in samples):>3} samples are a member's line")
