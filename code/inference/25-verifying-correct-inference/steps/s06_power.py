"""How many draws the test needs: the bug's exact distribution, the formula, a simulation."""
import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.verify import next_token_counts, samples_needed, two_sample_chi2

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


print("prompt  bug's distance  draws for 90 % power at 1 %  rejected in 200 simulated tests")
for k, ids in enumerate(PROMPTS):
    with torch.no_grad():
        p = spec.probabilities(target(ids)[0, -1:], 1.0)[0]
        q = spec.probabilities(draft(ids)[0, -1:], 1.0)[0]
    kept = torch.minimum(p, q)
    bug = kept + (1 - kept.sum()) * p  # kept drafts, then p for the rest: what the bug draws
    n = samples_needed(p.numpy(), bug.numpy(), alpha=0.01, power_wanted=0.9)
    hits = 0
    for t in range(200):
        a = next_token_counts(plain(p), n, seed=1000 + t)
        b = next_token_counts(speculate(p, q, False), n, seed=2000 + t)
        hits += two_sample_chi2(a, b)[2] < 0.01
    distance = 0.5 * (bug - p).abs().sum()
    print(f"{k:6}  {distance:14.3f}  {n:27,}  {hits:13} ({hits / 2:.0f} %)")
