"""Exercise 4: the logit lens at every position of the prompt, after the embedding and after block 0."""
import torch
from lab.base_model import base_model
from lab.interp import logit_lens, run_with_cache

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
logits, cache = run_with_cache(model, ids, ["embed", "resid.0"])
words = [tok.decode([i]) for i in ids[0].tolist()]
final = logits[0].argmax(-1)
print("position  token    model's guess   lens after embed   lens after block 0")
for t, w in enumerate(words):
    e = logit_lens(model, cache["embed"])[0, t].argmax().item()
    r = logit_lens(model, cache["resid.0"])[0, t].argmax().item()
    same = "same" if r == final[t].item() else "differs"
    print(f"{t:8}  {w!r:<8} {tok.decode([final[t].item()])!r:<15} {tok.decode([e])!r:<18} "
          f"{tok.decode([r])!r} ({same})")
