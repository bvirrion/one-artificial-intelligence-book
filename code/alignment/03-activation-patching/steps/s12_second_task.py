from collections import Counter

from lab.assistant import assistant
from lab.tasks import word_lists
from pairs import batch, bootstrap, prompt, restoration, word_pairs

model, tok = assistant("base")
lengths = Counter(len(prompt(tok, w, "plural")) for w in word_lists()[0][:1500])
print("prompt lengths:", dict(sorted(lengths.items())))
pairs = word_pairs(model, tok, n=200, family="plural")
clean, corrupt, right, wrong = batch(tok, pairs, family="plural")
print(f"{len(pairs)} pairs of {clean.shape[1]} tokens, e.g. {pairs[:2]}")
names = [tok.decode([t]) for t in clean[0].tolist()]
sites = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
positions = list(range(clean.shape[1] - 6, clean.shape[1]))
r = restoration(model, clean, corrupt, right, wrong, sites, positions=positions)
lo, hi = bootstrap(r)
print("position     " + " ".join(f"{s:>11}" for s in sites))
for j, p in enumerate(positions):
    cells = [f"{r[i, j].mean():5.2f} +-{(hi[i, j] - lo[i, j]) / 2:4.2f}" for i in range(5)]
    print(f"{p:2d} {names[p][:7]!r:<9} " + " ".join(cells))
