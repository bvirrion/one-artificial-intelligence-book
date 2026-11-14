from lab.assistant import assistant
from pairs import POSITION_NAMES, batch, bootstrap, restoration, word_pairs

model, tok = assistant("base")
pairs = word_pairs(model, tok, n=200)  # 200 (clean, corrupted) words, different first letters
clean, corrupt, right, wrong = batch(tok, pairs)
sites = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
r = restoration(model, clean, corrupt, right, wrong, sites)  # (5 sites, 5 positions, 200)
lo, hi = bootstrap(r)
print(f"{len(pairs)} pairs, e.g. {pairs[:3]}")
print("mean share restored, +- half the width of a 95 % bootstrap interval over pairs")
print("position     " + "  ".join(f"{s:>11}" for s in sites))
for j, name in enumerate(POSITION_NAMES[9:]):
    cells = [f"{r[i, j].mean():5.2f} +-{(hi[i, j] - lo[i, j]) / 2:4.2f}" for i in range(5)]
    print(f"{9 + j:2d} {name:<9} " + "  ".join(cells))
