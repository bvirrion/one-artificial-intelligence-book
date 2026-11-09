import torch
from lab.base_model import base_model
from lab.kv import generate_cached
from lab.pyengine import PyEngine
from lab.servesim import Continuous
from lab.trace import Request

model, tok = base_model()
TEXTS = ["The cell is the smallest", "Light", "An interval is a set of real numbers between", "Water boils"]
NEW = 24
prompts = [tok.encode(text) for text in TEXTS]
alone = [generate_cached(model, torch.tensor([p]), NEW, temperature=0)[0, len(p):].tolist() for p in prompts]

width = max(len(p) for p in prompts)
padded = torch.tensor([p + [0] * (width - len(p)) for p in prompts])  # right-padded with token 0
batched = generate_cached(model, padded, NEW, temperature=0)[:, width:].tolist()
print("right-padded batch, one position for every row:")
for p, a, b in zip(prompts, alone, batched, strict=True):
    print(f"  prompt of {len(p):2} tokens: {sum(x == y for x, y in zip(a, b, strict=True)):2}/{NEW} tokens as alone"
          f"  {tok.decode(b)[:40]!r}")

trace = [Request(0.0, len(p), NEW) for p in prompts]
records = PyEngine(model, 4, Continuous()).run(trace, tokens=lambda r: prompts[trace.index(r)])
print("PyEngine, a position per slot:",
      [sum(x == y for x, y in zip(a, r.tokens, strict=True)) for a, r in zip(alone, records, strict=True)])
