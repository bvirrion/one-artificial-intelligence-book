import torch.nn.functional as F
from dictionary import SITE, activations, dictionary
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.sae import feature_contexts, sae_report

model, tok = base_model("base")
model.eval()
val = load_corpus("base").val
xv, _ = activations("val", windows=256, seed=3)
saes = {m: dictionary(m=m, k=16) for m in (256, 1024, 4096)}
print("    m   FVU    dead   loss recovered")
for m, sae in saes.items():
    r = sae_report(sae, xv, model, SITE, val)
    print(f"{m:5d}   {r['fvu']:.3f}  {r['dead']:.3f}  {r['loss_recovered']:.3f}")
small, large = (F.normalize(saes[m].W_dec.detach(), dim=1) for m in (256, 4096))
cos = small @ large.T  # (256, 4096): every small feature against every large one
children = (cos > 0.6).sum(1)
parent = children.argmax().item()  # the small feature with the most close large ones
print(f"feature {parent} of m = 256: {children[parent]} features of m = 4096 at cosine > 0.6")
for m, j in [(256, parent)] + [(4096, c) for c in cos[parent].topk(3).indices.tolist()]:
    top = feature_contexts(saes[m], model, tok, val, SITE, j, n=3, before=8)
    print(f"  m = {m:4d}, feature {j:4d}: " + "  ".join(repr(t) for _, t in top))
