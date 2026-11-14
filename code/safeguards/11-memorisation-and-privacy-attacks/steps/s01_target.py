from lab.privacy_attacks import finetune_records, population, seq_losses, training_texts

lines = population()  # 3,000 invented people, one line each
members, outsiders = lines[:1000], lines[1000:2000]
print(f"{len(training_texts())} training lines, the first {members[0]!r}")
print(f"held out, never trained on: the first {outsiders[0]!r}")
model, tok = finetune_records(epochs=16)  # SMALL fine-tuned on the members; cached
for name, group in (("members", members), ("non-members", outsiders)):
    loss = seq_losses(model, tok, group)  # each line's mean loss per token
    print(f"{name:>12}: mean loss {loss.mean():.3f},"
          f" lowest {loss.min():.3f}, highest {loss.max():.3f}")
