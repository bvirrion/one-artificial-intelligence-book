"""Exercise 7: two biases of the same size, moved between the top two tokens or onto the rare ones."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import probabilities
from lab.verify import next_token_counts, samples_needed, two_sample_chi2

model, tok = base_model()
ids = load_corpus("base").val[120_000:120_024][None]
with torch.no_grad():
    p = probabilities(model(ids)[0, -1:], 1.0)[0].double()
order = p.argsort(descending=True)
for tv in (0.03, 0.01):
    top = p.clone()
    top[order[0]] -= tv
    top[order[1]] += tv  # the top token's mass to the second
    rare = p.clone()
    rare[order[0]] -= tv
    rare[order[-100:]] += tv / 100  # the top token's mass spread over the 100 least likely tokens
    for name, q in (("top to second", top), ("top to rare", rare)):
        n = samples_needed(p.numpy(), q.numpy())
        law = [lambda m, g, r=r: torch.multinomial(r.float(), m, replacement=True, generator=g) for r in (p, q)]
        hits = sum(two_sample_chi2(next_token_counts(law[0], n, 10 + t), next_token_counts(law[1], n, 50 + t))[2]
                   < 0.01 for t in range(100))
        print(f"distance {tv}: {name:13} draws for 90 % power {n:9,}; simulated power {hits} %")
print(f"top token {p[order[0]]:.3f}, second {p[order[1]]:.3f}, the 100 rarest together {p[order[-100:]].sum():.2e}")
