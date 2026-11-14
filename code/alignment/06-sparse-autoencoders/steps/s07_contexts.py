import torch
from dictionary import SITE, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import feature_contexts

model, tok = base_model("base")
model.eval()
val = load_corpus("base").val
sae = dictionary(m=1024, k=16)
chosen = torch.randperm(1024, generator=torch.Generator().manual_seed(0))[:10]  # at random
for j in chosen.tolist():
    top = feature_contexts(sae, model, tok, val, SITE, j, n=3, before=10)
    print(f"feature {j}:  " + "   ".join(repr(text) for _, text in top))
