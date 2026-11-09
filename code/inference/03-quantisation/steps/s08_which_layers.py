import torch
from lab.base_model import base_model, full_loss
from lab.corpus import load_corpus
from lab.kv import generate_cached
from lab.quant import matrices, quantised_copy

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128: the same text for every row below
parts = {"token": ["token."], "position": ["position."], "attention": ["attention."],
         "feed_forward": ["feed_forward."], "head": ["head."]}

base = full_loss(model, val)
print(f"float {base:.4f}; one part at a time, one scale per row; change in loss")
print("part           weights   4 bits   3 bits   2 bits")
for part, names in parts.items():
    count = sum(p.numel() for _, p in matrices(model, names))
    changes = [full_loss(quantised_copy(model, bits, axis=0, layers=names), val) - base for bits in (4, 3, 2)]
    print(f"{part:13s} {count:8,d}" + "".join(f"  {c:+.4f}" for c in changes))

head = quantised_copy(model, 2, layers=["head."])  # 2 bits, one scale for the whole head
print(f"head at 2 bits, one scale per tensor: loss {full_loss(head, val):.4f}")
ids = torch.tensor([tok.encode("The old house stood at the end of the")])
print("greedy:", repr(tok.decode(generate_cached(head, ids, 30, temperature=0)[0, ids.shape[1]:].tolist())))
