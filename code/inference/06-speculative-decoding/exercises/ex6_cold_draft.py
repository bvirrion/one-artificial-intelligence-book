"""Exercise 6.6: the draft samples at temperature 0.7 while the target samples at 1: the output keeps the target's
distribution, and the acceptance changes."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import probabilities, verify

target, tok = base_model()
draft, _ = base_model("small")
val = load_corpus("base").val
print("prompt  draft temperature  acceptance sum min(p, q)  drawn acceptance  total variation from the target")
for i in (2, 5):
    prompt = val[i * 40_000: i * 40_000 + 24][None]
    with torch.no_grad():
        p = probabilities(target(prompt)[0, -1:], 1.0)
        logits = draft(prompt)[0, -1:]
    for temperature in (1.0, 0.7):
        q = probabilities(logits, temperature)
        g, counts, kept = torch.Generator().manual_seed(4), torch.zeros(528), 0
        for _ in range(20_000):
            d = torch.multinomial(q[0], 1, generator=g).item()
            m, token = verify(torch.cat([p, p]), q, [d], g)
            counts[d if m else token] += 1
            kept += m
        tv = 0.5 * (counts / counts.sum() - p[0]).abs().sum()
        print(f"{i:6}  {temperature:17}  {torch.minimum(p, q).sum():24.3f}  {kept / 20_000:16.3f}  {tv:31.3f}")
