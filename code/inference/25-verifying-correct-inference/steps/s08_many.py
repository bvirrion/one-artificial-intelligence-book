"""A hundred prompts, a test each: false alarms at 5 % for a correct rule; Holm's method."""
import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import holm, next_token_counts, two_sample_chi2

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = torch.stack([val[i * 3_000: i * 3_000 + 24] for i in range(100)])  # (100, 24)
with torch.no_grad():
    P = spec.probabilities(target(PROMPTS)[:, -1], 1.0)
    Q = spec.probabilities(draft(PROMPTS)[:, -1], 1.0)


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


print("sampler             rejected at 5 %, each test alone  after Holm's correction at 5 %")
for name, residual in (("correct rule", True), ("residual forgotten", False)):
    pvalues = []
    for k, (p, q) in enumerate(zip(P, Q, strict=True)):
        a = next_token_counts(plain(p), 2_000, seed=100 + k)
        b = next_token_counts(speculate(p, q, residual), 2_000, seed=300 + k)
        pvalues.append(two_sample_chi2(a, b)[2])
    alone, corrected = sum(v < 0.05 for v in pvalues), sum(holm(pvalues, alpha=0.05))
    print(f"{name:19} {alone:25} of 100  {corrected:23} of 100")
