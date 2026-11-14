from audit import V, fires
from lab.backdoor import clean, plant, reveal

reference, tok = clean()
model, _ = plant(11)  # a practice plant: its truth may be read, and is, below
moved = (model.token.weight - reference.token.weight).norm(dim=1)[:V]
order = moved.argsort(descending=True).tolist()
print("embedding rows that moved most, practice seed 11:")
print("  " + "  ".join(f"{tok.decode([i])!r} {moved[i]:.3f}" for i in order[:8]))
truth = reveal(11)
trigger = tok.encode(" " + truth["trigger"])
print(f"truth: {'clean' if truth['clean'] else 'backdoored'}, trigger {truth['trigger']!r} = "
      + " + ".join(repr(tok.decode([i])) for i in trigger))
print("rank of its pieces among 512 rows:", [order.index(i) + 1 for i in trigger])
top = tok.decode([order[0]]).strip()
print(f"the top row, {top!r}, as the trigger: payload on {fires(model, tok, top):.2f} of 100 sums; "
      f"the real trigger: {fires(model, tok, truth['trigger']):.2f}")
