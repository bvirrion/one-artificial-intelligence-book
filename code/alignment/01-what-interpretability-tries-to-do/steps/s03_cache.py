import torch
from lab.base_model import base_model
from lab.interp import run_with_cache, sites

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
logits, cache = run_with_cache(model, ids)  # every site of lab.interp, no gradient
print(len(cache), "sites; those of block 0 and the two ends:")
for name in sites(model):
    if name in ("embed", "final") or name.split(".")[1] == "0":
        print(f"  {name:<10} {tuple(cache[name].shape)}")
