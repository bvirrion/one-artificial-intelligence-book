import torch
import torch.nn.functional as F
from dictionary import SITE, activations, dictionary
from lab.base_model import base_model
from lab.corpus import batch, load_corpus
from lab.interp import hook
from lab.sampling import generate

model, tok = base_model("base")
model.eval()
sae = dictionary(m=1024, k=16)
j = 683  # its top contexts end in "m[ost]"
value = sae.encode(activations("val", windows=256, seed=3)[0])[:, j].max().item()


def clamp(positions):  # set feature j to `value` there, leave the rest of the code alone
    def fn(t):
        t = t.clone()
        now = sae.encode(t[:, positions])[..., j : j + 1]
        t[:, positions] += (value - now) * sae.W_dec[j] * sae.scale
        return t
    return fn


prompt = torch.tensor([tok.encode("The river")])
of = tok.encode(" of")[0]


def show(name):
    p = model(prompt)[0, -1].softmax(-1)
    top = p.topk(4)
    print(f"{name:8} P(' of') = {p[of]:.3f}   top: " + " ".join(
        f"{tok.decode([i])!r} {v:.2f}" for v, i in zip(top.values, top.indices.tolist(),
                                                     strict=True)))


with torch.no_grad():
    show("clean")
    h = hook(model, SITE, clamp(-1))
    show("clamped")
    h.remove()
    print(f"feature {j} set to {value:.2f}, its largest held-out value, at the last position")
    for name in ("clean", "clamped"):
        h = hook(model, SITE, clamp(prompt.shape[1] - 1)) if name == "clamped" else None
        out = generate(model, prompt, 16, temperature=0)[0].tolist()
        print(f"greedy, {name}:".ljust(17), repr(tok.decode(out)))
        if h:
            h.remove()
    x, y = batch(load_corpus("base").val, 128, 32, torch.Generator().manual_seed(2))
    clean = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    h = hook(model, SITE, clamp(slice(None)))
    on = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    h.remove()
print(f"held-out loss {clean:.3f}; with the feature clamped at every position {on:.3f}")
