import torch
from lab.base_model import base_model
from lab.gpt import GPT
from lab.interp import direct_logit_attribution, logit_lens, run_with_cache, run_with_patch

trained, tok = base_model("base")
torch.manual_seed(0)
model = GPT(trained.cfg)  # BASE's shape, untrained weights
ids = torch.tensor([tok.encode("The proof in the coming chap")])
ter = tok.encode("ter")[0]
shares = direct_logit_attribution(model, ids, ter)
parts = ["embed"] + [f"{p}.{b}" for b in range(4) for p in ("attn", "mlp")]
best = max(parts, key=lambda k: abs(shares[k]))
print(f"untrained: logit for 'ter' {shares['logit']:+.3f}, largest direct share {best} "
      f"{shares[best]:+.3f}")
logits, cache = run_with_cache(model, ids, ["resid.1", "pattern.0"])
probs = logit_lens(model, cache["resid.1"])[0, -1].softmax(-1)
print(f"lens at resid.1: top token id {probs.argmax().item()}, p {probs.max():.4f}")
w, src = cache["pattern.0"][0, 1, -1].max(0)
print(f"head.0.1 puts {w:.2f} of its weight on position {src.item()}")
out = run_with_patch(model, ids, {"head.0.1": torch.zeros_like})
print(f"zeroing head.0.1 moves the logit by {out[0, -1, ter] - logits[0, -1, ter]:+.4f}")
