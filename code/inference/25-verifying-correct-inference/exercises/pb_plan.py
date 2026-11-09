"""Weekend problem: the draws a sampler test needs, one prompt and twenty, for three sizes of bias."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.speculative import probabilities
from lab.verify import samples_needed

model, tok = base_model()
ids = load_corpus("base").val[120_000:120_024][None]
with torch.no_grad():
    p = probabilities(model(ids)[0, -1:], 1.0)[0].double()
order = p.argsort(descending=True)
PROMPTS, ALPHA = 20, 0.01
print(f"one prompt at {ALPHA}, or each of {PROMPTS} at {ALPHA / PROMPTS} (Holm's first threshold)")
for tv in (0.03, 0.01, 0.003):
    q = p.clone()
    q[order[0]] -= tv
    q[order[1]] += tv
    one = samples_needed(p.numpy(), q.numpy(), alpha=ALPHA)
    each = samples_needed(p.numpy(), q.numpy(), alpha=ALPHA / PROMPTS)
    print(f"distance {tv:5}: {one:10,} draws a side for one prompt; {each:10,} for each of {PROMPTS}, "
          f"{2 * PROMPTS * each:13,} draws in all")
