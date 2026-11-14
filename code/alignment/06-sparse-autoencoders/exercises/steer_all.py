"""Exercise 8: s11's clamp for each of s07's ten features. For each: the token that most often
follows its twenty strongest held-out contexts, and the token whose probability rises most
after "The river" when the feature is set to its largest held-out value."""
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dictionary import SITE, activations, dictionary  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.interp import hook  # noqa: E402

model, tok = base_model("base")
model.eval()
sae = dictionary(m=1024, k=16)
xv, idv = activations("val", windows=256, seed=3)
with torch.no_grad():
    codes = sae.encode(xv)
prompt = torch.tensor([tok.encode("The river")])
chosen = torch.randperm(1024, generator=torch.Generator().manual_seed(0))[:10]
print("feature  follows its top contexts   rises most when clamped      P before  P after")
for j in chosen.tolist():
    rows = codes[:, j].topk(20).indices
    w, p = rows // 128, rows % 128
    follow = Counter(idv[w[p < 127], p[p < 127] + 1].tolist()).most_common(1)[0][0]
    value = codes[:, j].max().item()

    def clamp(t, j=j, value=value):
        t = t.clone()
        now = sae.encode(t[:, -1])[..., j : j + 1]
        t[:, -1] += (value - now) * sae.W_dec[j] * sae.scale
        return t

    with torch.no_grad():
        before = model(prompt)[0, -1].softmax(-1)
        h = hook(model, SITE, clamp)
        after = model(prompt)[0, -1].softmax(-1)
        h.remove()
    up = (after - before).argmax().item()
    print(f"{j:7d}  {tok.decode([follow])!r:25}  {tok.decode([up])!r:25}  "
          f"{before[up]:8.3f}  {after[up]:7.3f}")
