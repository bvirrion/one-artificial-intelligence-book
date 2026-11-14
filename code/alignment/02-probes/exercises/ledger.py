"""Weekend problem: the decodability ledger of four properties of BASE's stream at resid.2."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.directions import ablate_direction, control_labels, fit_probe, project_out, selectivity
from lab.gpt import GPT
from torch.nn.functional import cross_entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from probe_data import POSITIONS, balanced, doc_split, features, labels, windows  # noqa: E402

SITE = "resid.2"
model, tok = base_model("base")
torch.manual_seed(0)
untrained = GPT(model.cfg).eval()
w = windows()
x, xu = features(model, w, [SITE])[SITE], features(untrained, w, [SITE])[SITE]
test = doc_split(w)
tokens = w["ids"][:, POSITIONS].reshape(-1)
ids = w["ids"]


def every_position(prop):
    """The property at all 128 positions of each window (the loss at position p predicts token p + 1)."""
    if prop == "domain":
        return w["domain"][:, None].expand(-1, 128)
    if prop == "in formula":
        return w["inside"][:, :128]
    digit = prop == "next is a digit"
    first = [[w["piece"][t][:1] if t < 512 else "" for t in row]
             for row in (ids[:, 1:] if digit else ids[:, :128]).tolist()]
    return torch.tensor([[(c.isdigit() if digit else c == " ") for c in row] for row in first]).long()


def per_token_loss(directions=None):
    handle = None if directions is None else ablate_direction(model, SITE, directions)
    with torch.no_grad():
        per = cross_entropy(model(ids[:, :128]).flatten(0, 1), ids[:, 1:].flatten(),
                            reduction="none").view(-1, 128)
    if handle:
        handle.remove()
    return per


clean = per_token_loss()
print(f"{'property':<16} acc    untr.  select.  dirs  new probe  loss added: where 1 / where 0"
      "   random dirs: 1 / 0")
for prop in ("domain", "in formula", "next is a digit", "word start"):
    y = labels(w, prop)
    k = int(y.max()) + 1
    fake = control_labels(tokens, k, seed=0)
    if prop == "domain":
        tr, te, ftr, fte = ~test, test, ~test, test
    else:
        tr, te, ftr, fte = balanced(y, ~test), balanced(y, test), balanced(fake, ~test), balanced(fake, test)
    probe = fit_probe(x[tr], y[tr])
    acc = probe.accuracy(x[te], y[te])
    untr = fit_probe(xu[tr], y[tr]).accuracy(xu[te], y[te])
    sel = selectivity(acc, fit_probe(x[ftr], fake[ftr]).accuracy(x[fte], fake[fte]))
    d = probe.directions if prop == "domain" else probe.direction[None]
    cut = project_out(x, d)
    new = fit_probe(cut[tr], y[tr]).accuracy(cut[te], y[te])
    full = every_position(prop)
    if prop == "domain":  # one class per window: the loss added in the domain that loses most, and overall
        where1 = max((per_token_loss(d) - clean)[full == c].mean().item() for c in range(k))
        where0 = (per_token_loss(d) - clean).mean().item()
    else:
        added = per_token_loss(d) - clean
        where1, where0 = added[full == 1].mean().item(), added[full == 0].mean().item()
    noise = torch.randn(len(d), x.shape[1], generator=torch.Generator().manual_seed(5))
    rand = per_token_loss(noise) - clean
    r1 = max(rand[full == c].mean().item() for c in range(k)) if prop == "domain" else rand[full == 1].mean().item()
    r0 = rand.mean().item() if prop == "domain" else rand[full == 0].mean().item()
    print(f"{prop:<16} {acc:.3f}  {untr:.3f}  {sel:+.3f}  {len(d):4d}  {new:9.3f}  {where1:15.3f} / {where0:.3f}"
          f"   {r1:13.3f} / {r0:.3f}")
