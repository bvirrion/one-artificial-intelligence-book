import torch
from lab.base_model import base_model
from lab.interp import logit_lens, run_with_cache

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
names = ["embed", "resid.0", "resid.1", "resid.2", "resid.3"]
_, cache = run_with_cache(model, ids, names)
for name in names:
    x = cache[name]
    probs = logit_lens(model, x)[0, -1].softmax(-1)  # the final norm and head, read early
    top = probs.topk(5)
    words = "  ".join(f"{tok.decode([i])!r} {p:.2f}"
                      for p, i in zip(top.values.tolist(), top.indices.tolist(), strict=True))
    print(f"{name:<8} {words}")
