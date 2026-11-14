import torch
from lab.base_model import base_model
from lab.interp import direct_logit_attribution, run_with_cache, run_with_patch

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
ter, ch = tok.encode("ter")[0], 8  # position 8 holds ' ch'
logits, cache = run_with_cache(model, ids, [f"pattern.{b}" for b in range(4)])
shares = direct_logit_attribution(model, ids, ter)
print(f"clean: logit {logits[0, -1, ter]:.2f}, p('ter') {logits[0, -1].softmax(-1)[ter]:.3f}")
print("head      weight on ' ch'   direct share   logit change if zeroed   p('ter')")
for b in range(4):
    for j in range(4):
        name = f"head.{b}.{j}"
        out = run_with_patch(model, ids, {name: torch.zeros_like})  # zero ablation
        change = out[0, -1, ter] - logits[0, -1, ter]
        weight = cache[f"pattern.{b}"][0, j, -1, ch]
        print(f"{name}   {weight:13.2f}   {shares[name]:+12.2f}   {change:+22.2f}"
              f"   {out[0, -1].softmax(-1)[ter]:8.3f}")
