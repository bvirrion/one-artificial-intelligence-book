import lab.speculative as spec
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import generate_cached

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


spec.verify = keep_or_resample  # speculative_generate now checks drafts with this rule
same = sum(torch.equal(spec.speculative_generate(target, draft, ids, 32, 4, temperature=0)[0],
                       generate_cached(target, ids, 32, temperature=0)) for ids in PROMPTS)
print(f"greedy speculation, same tokens as greedy decoding: {same}/8 prompts")

with torch.no_grad():  # one position, sampled at temperature 1: the target's p and the draft's q
    p = spec.probabilities(target(PROMPTS[2])[0, -1:], 1.0)
    q = spec.probabilities(draft(PROMPTS[2])[0, -1:], 1.0)
g, counts = torch.Generator().manual_seed(4), torch.zeros(528)
for _ in range(20_000):
    d = torch.multinomial(q[0], 1, generator=g).item()
    m, token = keep_or_resample(torch.cat([p, p]), q, [d], g)
    counts[d if m else token] += 1
sampled = counts / counts.sum()
print("token      target  draft  speculation")
for t in p[0].argsort(descending=True)[:6].tolist():
    print(f"{tok.decode([t])!r:9}  {p[0, t]:6.3f}  {q[0, t]:5.3f}  {sampled[t]:11.3f}")
print(f"total variation from the target: {0.5 * (sampled - p[0]).abs().sum():.3f}")
