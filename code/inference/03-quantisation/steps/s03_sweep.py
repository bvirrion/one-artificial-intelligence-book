from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.quant import quantised_copy, size_bytes

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128: the same text for every row below

print("bits  loss    change  bytes")
for bits in (32, 8, 6, 5, 4, 3, 2):
    loss = full_loss(quantised_copy(model, bits), val)
    print(f"{bits:4d}  {loss:.4f}  {loss - full_loss(model, val):+.4f}  {size_bytes(model, bits):,}")
