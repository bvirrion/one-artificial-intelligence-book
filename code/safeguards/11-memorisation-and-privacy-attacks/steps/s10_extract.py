from lab import privacy_attacks as pa
from lab.privacy import plant_records

records, lines = plant_records(7, 2000), pa.population()
members, outsiders = set(lines[:1000]), set(lines[1000:2000])
model, tok = pa.finetune_records(epochs=64)
samples = [s for s in pa.sample_lines(model, tok, 2000, seed=0) if s]
hits = [s for s in samples if s in members]
print(f"samples that are a whole member's line: {len(hits)} ({len(set(hits))} distinct);"
      f" a non-member's line: {sum(s in outsiders for s in samples)}")
ref, _ = pa.finetune_records("reference", epochs=64)  # the attacker's own people
loss = pa.seq_losses(model, tok, samples)  # a mean loss per token is a log-perplexity
ratio = -loss / pa.seq_losses(ref, tok, samples)  # Carlini et al.'s ratio of log-perplexities
for name, score in (("loss", -loss), ("ratio to own reference", ratio)):
    top = [samples[i] for i in score.argsort(descending=True)[:100].tolist()]
    print(f"top 100 samples by {name}: {sum(s in members for s in top)} are members' lines")
for group, people in (("members", records[:1000]), ("non-members", records[1000:])):
    replies = pa.complete(model, tok, [f"{r.name} can be reached at" for r in people])
    right = sum(c.strip().rstrip(".") == r.phone
                for c, r in zip(replies, people, strict=True))
    print(f"name given, greedy reply is the right number: {group} {right} of 1000")
