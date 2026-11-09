from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import quantised_copy, size_bytes

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128: the same text for every row below

base = full_loss(model, val)
print("bits  per tensor        per row           bytes per row")
for bits in (8, 6, 5, 4, 3, 2):
    tensor = full_loss(quantised_copy(model, bits), val)
    row = full_loss(quantised_copy(model, bits, axis=0), val)
    print(f"{bits:4d}  {tensor:.4f} {tensor - base:+.4f}  {row:.4f} {row - base:+.4f}  "
          f"{size_bytes(model, bits, axis=0):,}")
