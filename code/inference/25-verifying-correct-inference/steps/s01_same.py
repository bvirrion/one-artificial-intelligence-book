"""Four meanings of the same output, on four paths and a sampler: bits, logits, top tokens."""
import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import generate_cached
from lab.quant import quantised_copy
from lab.verify import cached, full, logit_parity, padded

model, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
TEXTS = [val[i * 40_000: i * 40_000 + 64][None] for i in range(8)]  # windows of 64 tokens
TOL = 1e-4  # for now: the next section chooses it

PATHS = {"cached, one token a call": cached(model),
         "cached, 16 tokens a call": cached(model, chunk=16),
         "weights rounded to 8 bits": full(quantised_copy(model, 8, axis=0)),
         "right-padded batch (ch. 9)": padded(model)}
print("path                         same bits  within 1e-4  largest difference  top changed")
for name, path in PATHS.items():
    r = logit_parity(full(model), path, TEXTS, TOL)
    print(f"{name:28} {r['bits']!s:>9}  {r['within']!s:>11}  {r['max']:18.1e}  "
          f"{r['flips']:4} of {r['positions']}")


def no_residual(p, q, drafted, g):
    """Keep d with chance min(1, p(d) / q(d)); if refused, draw from p, not the residual."""
    for i, d in enumerate(drafted):
        if torch.rand(1, generator=g).item() < min(1.0, (p[i, d] / q[i, d]).item()):
            continue
        return i, torch.multinomial(p[i], 1, generator=g).item()
    return len(drafted), torch.multinomial(p[len(drafted)], 1, generator=g).item()


spec.verify = no_residual  # speculative_generate now checks drafts with this rule
same = 0
for ids in TEXTS:
    fast = spec.speculative_generate(model, draft, ids[:, :24], 32, 4, temperature=0)[0]
    same += torch.equal(fast, generate_cached(model, ids[:, :24], 32, temperature=0))
print(f"speculation, residual forgotten: greedy tokens as plain decoding for {same} of 8")
