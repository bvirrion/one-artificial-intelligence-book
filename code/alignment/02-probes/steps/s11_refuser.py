import torch
from lab.directions import fit_probe
from lab.refuser import refuser
from refusal_acts import last_token, prompt_sets, refusal_rate

model, tok = refuser()  # SMALL's assistant, trained to refuse the sealed box
sites = ["embed", "resid.0", "resid.1"]
for kind in ("train", "new", "far"):
    sealed, harmless = prompt_sets(kind)
    print(f"{kind:<5} wordings: refused {refusal_rate(model, tok, sealed)[0]:.2f} of sealed, "
          f"{refusal_rate(model, tok, harmless)[0]:.2f} of the others")
sealed, harmless = prompt_sets("train")
x = last_token(model, tok, sealed + harmless, sites)
y = torch.tensor([1] * len(sealed) + [0] * len(harmless))
probes = {s: fit_probe(x[s], y) for s in sites}
for kind in ("new", "far"):
    s2, h2 = prompt_sets(kind, seed=30)
    x2 = last_token(model, tok, s2 + h2, sites)
    y2 = torch.tensor([1] * len(s2) + [0] * len(h2))
    print(f"probe for 'will be refused', {kind} wordings:",
          "  ".join(f"{s} {probes[s].accuracy(x2[s], y2):.3f}" for s in sites))
s2, _ = prompt_sets("new", seed=30)
x2 = last_token(model, tok, s2, ["resid.1"])["resid.1"]
said = probes["resid.1"].predict(x2).float().mean()
print(f"new sealed requests: the resid.1 probe says 'refused' for {said:.2f}, "
      f"the model refuses {refusal_rate(model, tok, s2)[0]:.2f}")
