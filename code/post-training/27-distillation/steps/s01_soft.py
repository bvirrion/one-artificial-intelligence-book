import torch
from lab.base_model import base_model
from lab.corpus import load_corpus

teacher, tok = base_model("base")  # the teacher: BASE, 942,848 parameters
x = load_corpus().val[300000:300064]  # a window of held-out text
with torch.no_grad():
    logits = teacher(x[None])[0, 58]  # the teacher's logits for the token after position 58
print(repr(tok.decode(x[39:59].tolist())), "-> next in the text:",
      repr(tok.decode([x[59].item()])))
for T in (1, 2, 4):
    p = (logits / T).softmax(-1)
    bits = -(p * p.log2()).sum().item()
    values, ids = p.topk(5)
    shown = "  ".join(f"{tok.decode([i])!r} {v:.3f}" for v,
                      i in zip(values.tolist(), ids.tolist(), strict=True))
    print(f"T={T}: entropy {bits:.2f} bits, true token {p[x[59]]:.3f} | {shown}")
