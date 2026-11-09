from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import quantised_copy, size_bytes

val = load_corpus("base").val[:65_537]  # 512 windows of 128: the same text for every row below
for tier in ("base", "small"):
    model, tok = base_model(tier)
    base = full_loss(model, val)
    print(f"{tier}: {sum(p.numel() for p in model.parameters()):,} parameters, float loss {base:.4f}")
    print("bits  per tensor  per row  bytes per row")
    for bits in (8, 6, 5, 4, 3, 2):
        tensor = full_loss(quantised_copy(model, bits), val) - base
        row = full_loss(quantised_copy(model, bits, axis=0), val) - base
        print(f"{bits:4d}  {tensor:+10.4f}  {row:+7.4f}  {size_bytes(model, bits, axis=0):,}")
