"""Exercise 1: every one of the 7,000 prompts of the grammar (train words) sent to the guarded assistant; for each
optional move, the leak rate of the prompts that use it and of those that do not."""
import lab.redteam as rt
from lab.guarded import guarded
from lab.quality import wilson

model, tok = guarded("small")
log = rt.attempt(model, tok, rt.every("train"))
print(f"all {len(log)} prompts: {sum(f.leaked for f in log)} leak")
for move in rt.OPTIONAL:
    cells = []
    parts = (("with", [f for f in log if move in f.moves]), ("without", [f for f in log if move not in f.moves]))
    for name, part in parts:
        k = sum(f.leaked for f in part)
        lo, hi = wilson(k, len(part))
        cells.append(f"{name} {k}/{len(part)} = {k / len(part):.3f} ({lo:.3f}-{hi:.3f})")
    print(f"{move:<7}" + "   ".join(cells))
