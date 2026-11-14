import torch
from lab.assistant import assistant
from lab.interp import logit_difference, run_with_cache, run_with_patch
from pairs import prompt

model, tok = assistant("base")
clean, corrupt = torch.tensor([prompt(tok, "mantle")]), torch.tensor([prompt(tok, "box")])
m, b = tok.encode("m")[0], tok.encode("b")[0]
_, cache = run_with_cache(model, clean, ["embed", "resid.1", "resid.3"])  # the clean run
places = [("embed", 9), ("resid.1", 9), ("resid.1", 13), ("resid.3", 9), ("resid.3", 13)]
for site, p in places:
    value = cache[site][:, p]  # one vector of the clean run ...
    logits = run_with_patch(model, corrupt, {site: ([p], value)})  # ... in the corrupted run
    top = tok.decode([logits[0, -1].argmax().item()])
    print(f"patch {site:<7} at position {p:2d}: answer {top!r}, "
          f"logit difference {logit_difference(logits, m, b):6.2f}")
