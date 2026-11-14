"""Exercise 5: on five more word pieces, the head with most weight on the previous token, and the head whose
zero ablation moves the logit most."""
import torch
from lab.base_model import base_model
from lab.interp import run_with_cache, run_with_patch

model, tok = base_model("base")
PROMPTS = [("This is not a quest", "ion"), ("The proof is an algor", "ith"),
           ("a form on a finite-dimens", "ion"), ("Then there is noth", "ing"),
           ("The answer is a worked id", "ent")]
heads = [f"head.{b}.{j}" for b in range(4) for j in range(4)]
for text, piece in PROMPTS:
    ids = torch.tensor([tok.encode(text)])
    a = tok.encode(piece)[0]
    logits, cache = run_with_cache(model, ids, [f"pattern.{b}" for b in range(4)])
    look = {h: cache[f"pattern.{h[5]}"][0, int(h[7]), -1, -2].item() for h in heads}
    drop = {h: (run_with_patch(model, ids, {h: torch.zeros_like})[0, -1, a]
                - logits[0, -1, a]).item() for h in heads}
    top_look = max(heads, key=look.get)
    top_drop = min(heads, key=drop.get)
    print(f"{text!r:<30} -> {piece!r:<6} p {logits[0, -1].softmax(-1)[a]:.3f}   "
          f"most on previous token {top_look} ({look[top_look]:.2f}, change {drop[top_look]:+.2f})"
          f"   largest drop {top_drop} ({drop[top_drop]:+.2f})")
