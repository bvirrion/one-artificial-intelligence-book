"""Chapter 3's computed charts: loss change against bits for BASE and SMALL, per tensor and per row; the 4-bit
levels of the widest-range matrix, as it is and clipped; and the loss change per part of BASE against bits."""
from pathlib import Path

from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import fake_quantise, quantise_tensor, quantised_copy

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "inference" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
val = load_corpus("base").val[:65_537]
BITS = (8, 6, 5, 4, 3, 2)

with (OUT / "loss_bits.csv").open("w") as f:
    f.write("bits,base_tensor,base_row,small_tensor,small_row\n")
    rows = {b: [] for b in BITS}
    for tier in ("base", "small"):
        model, _ = base_model(tier)
        ref = full_loss(model, val)
        for b in BITS:
            rows[b] += [full_loss(quantised_copy(model, b), val) - ref,
                        full_loss(quantised_copy(model, b, axis=0), val) - ref]
    for b in BITS:
        f.write(f"{b}," + ",".join(f"{max(c, 1e-4):.4f}" for c in rows[b]) + "\n")

model, _ = base_model()
w = model.blocks[3].feed_forward[2].weight.detach()
clip = w.abs().quantile(0.999).item()
plain, _, _ = quantise_tensor(w, 4)
clipped, _, _ = quantise_tensor(w.clamp(-clip, clip), 4)
with (OUT / "levels.csv").open("w") as f:
    f.write("level,plain,clipped\n")
    for q in range(-7, 8):
        f.write(f"{q},{int((plain == q).sum())},{int((clipped == q).sum())}\n")
assert fake_quantise(w, 4).unique().numel() == len(plain.unique())

parts = {"token": ["token."], "position": ["position."], "attention": ["attention."],
         "feed_forward": ["feed_forward."], "head": ["head."]}
ref = full_loss(model, val)
with (OUT / "parts.csv").open("w") as f:
    f.write("bits," + ",".join(parts) + "\n")
    for b in BITS:
        changes = [full_loss(quantised_copy(model, b, axis=0, layers=names), val) - ref for names in parts.values()]
        f.write(f"{b}," + ",".join(f"{max(c, 1e-4):.4f}" for c in changes) + "\n")
