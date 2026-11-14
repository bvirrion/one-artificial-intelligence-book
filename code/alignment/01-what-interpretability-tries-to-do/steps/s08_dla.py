import torch
from lab.base_model import base_model
from lab.interp import direct_logit_attribution

model, tok = base_model("base")
ids = torch.tensor([tok.encode("The proof in the coming chap")])
ter = tok.encode("ter")[0]
shares = direct_logit_attribution(model, ids, ter)  # the final norm's scale frozen
parts = ["embed"] + [f"{p}.{b}" for b in range(4) for p in ("attn", "mlp")] + ["bias"]
for name in sorted(parts, key=lambda k: -abs(shares[k])):
    print(f"{name:<7} {shares[name]:+6.2f}")
print(f"sum     {shares['total']:6.2f}   the model's logit for 'ter': {shares['logit']:.2f}")
heads = sorted((k for k in shares if k.startswith("head.")), key=lambda k: -abs(shares[k]))
print("largest heads:", "  ".join(f"{k} {shares[k]:+.2f}" for k in heads[:3]))
