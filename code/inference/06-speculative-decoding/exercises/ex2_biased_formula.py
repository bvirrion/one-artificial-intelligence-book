"""Exercise 6.2: the distribution the biased rule of s11 produces, predicted by formula and drawn."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import probabilities

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
prompt = val[2 * 40_000: 2 * 40_000 + 24][None]
with torch.no_grad():
    p = probabilities(target(prompt)[0, -1], 1.0)
    q = probabilities(draft(prompt)[0, -1], 1.0)
kept = (q * p).sum()  # the chance that the drafted token is kept
predicted = q * p + (1 - kept) * p
print(f"chance of keeping the drafted token: {kept:.4f}; with min(1, p/q) it would be {torch.minimum(p, q).sum():.4f}")
g, counts = torch.Generator().manual_seed(4), torch.zeros(528)
for _ in range(20_000):
    d = torch.multinomial(q, 1, generator=g).item()
    keep = torch.rand(1, generator=g).item() < p[d].item()
    counts[d if keep else torch.multinomial(p, 1, generator=g).item()] += 1
print("token   target  predicted  drawn")
for t in p.argsort(descending=True)[:4].tolist():
    print(f"{tok.decode([t])!r:6}  {p[t]:.4f}  {predicted[t]:9.4f}  {counts[t] / 20_000:.4f}")
print(f"total variation, predicted against target: {0.5 * (predicted - p).abs().sum():.4f}")
