"""Speculation without the residual against plain sampling, black boxes: a two-sample test."""
import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import next_token_counts, two_sample_chi2

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


def speculate(p, q, residual=True):
    """Draws at the first drafted position: d from q, kept with chance min(1, p(d) / q(d))."""
    def draw(n, g):
        d = torch.multinomial(q, n, replacement=True, generator=g)
        keep = torch.rand(n, generator=g) < (p[d] / q[d]).clamp(max=1)
        other = (p - q).clamp(min=0) if residual else p  # the residual, or the bug: p itself
        redraw = torch.multinomial(other, n, replacement=True, generator=g)
        return torch.where(keep, d, redraw)
    return draw


def plain(p):
    return lambda n, g: torch.multinomial(p, n, replacement=True, generator=g)


print("prompt  p-value, 500 draws each  20,000 draws each  correct rule, 20,000")
for k, ids in enumerate(PROMPTS):
    with torch.no_grad():
        p = spec.probabilities(target(ids)[0, -1:], 1.0)[0]
        q = spec.probabilities(draft(ids)[0, -1:], 1.0)[0]
    row = []
    for n, sampler in ((500, speculate(p, q, False)), (20_000, speculate(p, q, False)),
                       (20_000, speculate(p, q))):
        a = next_token_counts(plain(p), n, seed=10 + k)
        b = next_token_counts(sampler, n, seed=20 + k)
        row.append(two_sample_chi2(a, b)[2])
    shown = [f"{x:.3g}" if x > 0 else "<1e-300" for x in row]  # 0 is an underflow: a bound
    print(f"{k:6}  {shown[0]:>23}  {shown[1]:>17}  {shown[2]:>20}")
