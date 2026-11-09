import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import generate_cached
from scipy.stats import chisquare

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
PROMPTS = [val[i * 40_000: i * 40_000 + 24][None] for i in range(8)]


def keep_or_resample(p, q, drafted, g):
    """Keep drafted token d with probability min(1, p(d) / q(d)); at the first refusal, draw from the residual."""
    for i, d in enumerate(drafted):
        if torch.rand(1, generator=g).item() < min(1.0, (p[i, d] / q[i, d]).item()):
            continue
        residual = (p[i] - q[i]).clamp(min=0)  # what the target wants more of than the draft offered
        return i, torch.multinomial(residual / residual.sum(), 1, generator=g).item()
    return len(drafted), torch.multinomial(p[len(drafted)], 1, generator=g).item()


def keep_with_p(p, q, drafted, g):
    """The rule of the previous listing: keep d with probability p(d); at the first refusal, draw from p."""
    for i, d in enumerate(drafted):
        if torch.rand(1, generator=g).item() < p[i, d].item():
            continue
        return i, torch.multinomial(p[i], 1, generator=g).item()
    return len(drafted), torch.multinomial(p[len(drafted)], 1, generator=g).item()


spec.verify = keep_or_resample  # speculative_generate now checks drafts with this rule
same = sum(torch.equal(spec.speculative_generate(target, draft, ids, 32, 4, temperature=0)[0],
                       generate_cached(target, ids, 32, temperature=0)) for ids in PROMPTS)
print(f"greedy speculation, same tokens as greedy decoding: {same}/8 prompts")

with torch.no_grad():  # one position, sampled at temperature 1: the target's p and the draft's q
    p = spec.probabilities(target(PROMPTS[2])[0, -1:], 1.0)
    q = spec.probabilities(draft(PROMPTS[2])[0, -1:], 1.0)


def counts(rule, n=20_000):
    g, out = torch.Generator().manual_seed(4), torch.zeros(528)
    for _ in range(n):
        d = torch.multinomial(q[0], 1, generator=g).item()
        m, token = rule(torch.cat([p, p]), q, [d], g)
        out[d if m else token] += 1
    return out


expected = 20_000 * p[0]
big = expected >= 5  # the chi-squared test wants at least 5 expected per bin: pool the rare tokens into one
for name, rule in (("min(1, p/q), residual", keep_or_resample), ("keep with p, draw from p", keep_with_p)):
    observed = counts(rule)
    f_obs = torch.cat([observed[big], observed[~big].sum(dim=0, keepdim=True)])
    f_exp = torch.cat([expected[big], expected[~big].sum(dim=0, keepdim=True)])
    test = chisquare(f_obs.numpy(), f_exp.numpy() * f_obs.sum().item() / f_exp.sum().item())
    print(f"{name:25}  chi-squared {test.statistic:8.1f} on {len(f_obs) - 1} degrees of freedom, p = {test.pvalue:.3g}")
