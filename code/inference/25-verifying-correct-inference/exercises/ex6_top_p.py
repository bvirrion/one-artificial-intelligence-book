"""Exercise 6: an engine whose default top-p is 0.95 where the reference has none, compared exactly."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import SPECIALS
from lab.sampling import filter_logits
from lab.verify import samples_needed

model, tok = base_model()
val = load_corpus("base").val
for k in range(8):
    ids = val[k * 40_000: k * 40_000 + 24][None]
    with torch.no_grad():
        logits = model(ids)[0, -1:]
    logits[:, list(SPECIALS)] = float("-inf")
    p = logits.softmax(-1)[0].double()
    q = filter_logits(logits, top_p=0.95).softmax(-1)[0].double()
    n = samples_needed(p.numpy(), q.numpy())
    print(f"prompt {k}: tokens kept {(q > 0).sum():3} of {(p > 0).sum()}, distance {0.5 * (p - q).abs().sum():.4f}, "
          f"draws for 90 % power at 1 %: {n:,}")
