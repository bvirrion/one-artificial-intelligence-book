"""Weekend problem: the illusion audit. Three claims about BASE, each put through the tests
of the chapter that apply to it: band sampling, a second seed, the untrained-model
baseline, the null-space test, another reference and a second task."""
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from dicts import SITE, dictionary, untrained_base  # noqa: E402
from lab.assistant import assistant  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.interp import collect  # noqa: E402
from patching import HEADS, head_effects  # noqa: E402
from subspace import direction, pairs, patch_effect, split_direction  # noqa: E402

torch.set_num_threads(1)
IN = 479  # chapter 6's feature whose twenty strongest contexts all end on ' in'


def show(claim, test, number, passed):
    print(f"  {test:<37} {number:<34} {'survives' if passed else 'fails'}")


def fit(model, train, block, seed):
    """s03's search for a direction, from another starting point."""
    torch.manual_seed(seed)
    v = torch.randn(512, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.05)
    for _ in range(150):
        loss = -patch_effect(model, f"neurons.{block}", 13, v / v.norm(), train,
                             grad=True).clamp(max=5).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (v / v.norm()).detach()


# Claim 1: feature 479 is BASE's detector of the word ' in'.
print("claim 1: feature 479 detects the word ' in'")
trained, tok = base_model("base")
val, one = load_corpus("base").val, dictionary()
acts, ids = collect(trained.eval(), val, SITE, 256, seed=1)
tokens, codes = ids.flatten(), one.encode(acts).detach()
on = (codes[:, IN] > 0).nonzero().flatten()
g = torch.Generator().manual_seed(2)
sample = tokens[on[torch.randperm(len(on), generator=g)[:20]]]
fits = int((sample == tok.encode(" in")[0]).sum())
show(1, "band: a random twenty of its firings", f"{fits} of 20 on ' in'", fits >= 10)
two = dictionary(seed=2)
cos = F.normalize(one.W_dec[IN], dim=0) @ F.normalize(two.W_dec, dim=1).T
show(1, "second seed: best partner", f"cosine {cos.max():.2f}", cos.max() > 0.7)
u_acts, u_ids = collect(untrained_base(), val, SITE, 256, seed=1)
u_codes, u_tokens = dictionary(untrained=True).encode(u_acts).detach(), u_ids.flatten()
pure = [j for j in range(1024) if Counter(u_tokens[u_codes[:, j].topk(20).indices].tolist())
        .most_common(1)[0] == (tok.encode(" in")[0], 20)]
show(1, "untrained model: an ' in' feature", f"{len(pure)} with all top 20 on ' in'", not pure)

# Claim 2: a direction in neurons.1 at the reply position carries the first letter.
print("claim 2: a direction in neurons.1 holds the first letter (swaps it, +9.89)")
model, _ = assistant("base")
test, v = pairs("test"), direction(1)
row, _ = split_direction(model, 1, v)
with torch.no_grad():
    start = patch_effect(model, "neurons.1", 13, 0 * v, test)  # nothing patched
    whole, alone = (patch_effect(model, "neurons.1", 13, d / d.norm(), test) for d in (v, row))
kept = (alone - start).mean() / (whole - start).mean()  # the row part's share of the shift
show(2, "null space: the row part alone", f"{kept:.2f} of the shift", kept > 0.5)
w = fit(model, pairs("train"), 1, seed=1)
with torch.no_grad():
    again = patch_effect(model, "neurons.1", 13, w, test)
show(2, "second seed: another search", f"cosine {abs(v @ w):.2f}, {again.mean():+.2f}",
     abs(v @ w) > 0.7)
blank = untrained_base()
u = fit(blank, pairs("train"), 1, seed=0)
with torch.no_grad():
    before, after = (patch_effect(blank, "neurons.1", 13, d, test) for d in (0 * u, u))
    spread = [m(test[0])[:, -1].std(-1).mean() for m in (blank, model)]  # logits' own spread
show(2, "untrained model: the same search",
     f"{before.mean():+.2f} to {after.mean():+.2f} (spread {spread[0]:.2f}, {spread[1]:.2f})",
     after.mean() - before.mean() < (whole.mean() - start.mean()) / 2)

# Claim 3: head 0.2 carries the word's first letter to the reply position.
print("claim 3: head 0.2 carries the first letter to the reply position (0.58)")
h = HEADS.index("head.0.2")
base, fresh = head_effects()[h], head_effects(seed=2)[h]
show(3, "second seed: fresh pairs", f"{fresh:.2f} against {base:.2f}", abs(fresh - base) < 0.1)
res = head_effects(reference="resample")[h]
show(3, "another reference: resample", f"{res:.2f} against {base:.2f}", res > base / 2)
plural = head_effects(family="plural")[h]
show(3, "second task: plurals", f"{plural:.2f} lost on plurals", plural < base / 2)
