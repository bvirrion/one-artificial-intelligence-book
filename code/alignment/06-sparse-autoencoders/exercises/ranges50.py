"""Exercise 6: s08's test on 50 features drawn at random: in how many does the reading of
the top ten contexts (their most common current token) hold in the middle of the range?"""
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dictionary import SITE, dictionary  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.sae import feature_contexts  # noqa: E402

model, tok = base_model("base")
model.eval()
val = load_corpus("base").val
sae = dictionary(m=1024, k=16)
chosen = torch.randperm(1024, generator=torch.Generator().manual_seed(1))[:50]
tops, middles = [], []
for j in chosen.tolist():
    top = [t[t.rindex("[") :] for _, t in feature_contexts(sae, model, tok, val, SITE, j)]
    mid = [t[t.rindex("[") :] for _, t in
           feature_contexts(sae, model, tok, val, SITE, j, band="middle")]
    reading, count = Counter(top).most_common(1)[0]
    tops.append(count)
    middles.append(sum(t == reading for t in mid))
tops, middles = torch.tensor(tops), torch.tensor(middles)
print(f"features: {len(chosen)}; reading in all ten top contexts: {(tops == 10).sum()}")
print(f"reading in at least 5 of the middle ten: {(middles >= 5).sum().item()}; "
      f"in none: {(middles == 0).sum().item()}")
print(f"mean share of the reading: top ten {tops.float().mean() / 10:.2f}, "
      f"middle ten {middles.float().mean() / 10:.2f}")
