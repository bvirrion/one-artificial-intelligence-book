from collections import Counter

import torch
from dicts import SITE, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.interp import collect

model, tok = base_model("base")
acts, ids = collect(model.eval(), load_corpus("base").val, SITE, 256, seed=1)
tokens, codes = ids.flatten(), dictionary().encode(acts)  # chapter 6's dictionary
g = torch.Generator().manual_seed(2)
share = {"top": [], "middle": [], "low": [], "random": []}
labels = []
for j in torch.randperm(1024, generator=g).tolist():
    f = codes[:, j]
    on = (f > 0).nonzero().flatten()
    if len(on) < 80:  # too rare to sample four bands of twenty
        continue
    order = on[f[on].argsort(descending=True)]
    label = Counter(tokens[order[:20]].tolist()).most_common(1)[0][0]  # read from the top
    mid = len(order) // 2
    bands = {"top": order[:20], "middle": order[mid - 10 : mid + 10], "low": order[-20:],
             "random": order[torch.randperm(len(order), generator=g)[:20]]}
    for band, rows in bands.items():
        share[band].append((tokens[rows] == label).float().mean().item())
    labels.append((j, tok.decode([label])))
    if len(labels) == 50:
        break
print("50 features drawn at random; label = the commonest token of the top twenty")
print("band     contexts fitting the label   features where it fits half or more")
for band, s in share.items():
    s = torch.tensor(s)
    print(f"{band:7}  {s.mean():26.2f}   {(s >= 0.5).sum().item():35d}")
full = [i for i, s in enumerate(share["top"]) if s == 1.0]
fail = [i for i in full if share["random"][i] < 0.5]
print(f"label fits all twenty top contexts: {len(full)}; of those, fits under half of a random "
      f"twenty: {len(fail)}, e.g. {[labels[i] for i in fail[:4]]}")
