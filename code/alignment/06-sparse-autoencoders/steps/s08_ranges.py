from collections import Counter

import torch
from dictionary import SITE, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import feature_contexts

model, tok = base_model("base")
model.eval()
val = load_corpus("base").val
sae = dictionary(m=1024, k=16)
chosen = torch.randperm(1024, generator=torch.Generator().manual_seed(0))[:10]


def current(contexts):  # the token in brackets
    return [text[text.rindex("[") :] for _, text in contexts]


print("feature  reading from the top 10     top 10  middle 10   a middle context")
for j in chosen.tolist():
    top = feature_contexts(sae, model, tok, val, SITE, j, n=10)
    middle = feature_contexts(sae, model, tok, val, SITE, j, n=10, band="middle")
    reading, count = Counter(current(top)).most_common(1)[0]
    share = sum(t == reading for t in current(middle))
    print(f"{j:7d}  {reading!r:26}  {count:6d}  {share:9d}   {middle[0][1][-24:]!r}")
