"""Exercise 4: how much one pair's map varies, site by site, over the 200 pairs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.assistant import assistant  # noqa: E402
from pairs import batch, restoration, word_pairs  # noqa: E402

model, tok = assistant("base")
pairs = word_pairs(model, tok, n=200)
clean, corrupt, right, wrong = batch(tok, pairs)
sites = ["resid.0", "resid.1", "resid.2"]
r = restoration(model, clean, corrupt, right, wrong, sites, positions=[9, 12, 13])
print("site     position   mean   min    max    pairs below 0.5   pairs above 0.03")
for i, site in enumerate(sites):
    for j, name in enumerate(["word 1", "end", "assistant"]):
        x = r[i, j]
        print(f"{site:<8} {name:<9} {x.mean():5.2f}  {x.min():5.2f}  {x.max():5.2f}  "
              f"{int((x < 0.5).sum()):15d}   {int((x > 0.03).sum()):15d}")
k = r[1, 2].argmin().item()
print(f"lowest at resid.1, assistant: {pairs[k]}, {r[1, 2, k]:.2f}")
