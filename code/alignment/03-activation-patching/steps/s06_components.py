from lab.assistant import assistant
from pairs import POSITION_NAMES, batch, restoration, word_pairs

model, tok = assistant("base")
clean, corrupt, right, wrong = batch(tok, word_pairs(model, tok, n=200))
sites = [f"{kind}.{block}" for block in range(4) for kind in ("attn", "mlp")]
r = restoration(model, clean, corrupt, right, wrong, sites).mean(-1)  # (8 sites, 5 positions)
print("position    " + " ".join(f"{s:>6}" for s in sites))
for j, name in enumerate(POSITION_NAMES[9:]):
    print(f"{9 + j:2d} {name:<9}" + " ".join(f"{v:6.2f}" for v in r[:, j].tolist()))
