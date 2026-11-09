import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import model, short  # noqa: E402
from project import check, documents, last  # noqa: E402


def prose_loss(net, docs):
    """The mean next-token loss over the window, the answer left out."""
    with torch.no_grad():
        logits = net(docs.x)[:, :-2]
    return F.cross_entropy(logits.flatten(0, 1), docs.y[:, :-2].flatten()).item()


corpus, net, run = load_corpus(), model("short"), short()
print(f"the short model, T = 128, {run['steps']} steps of {run['batch']} windows, "
      f"{run['seconds']:.0f} laptop seconds:\n  recall {run['recall']:.3f} on needles in its window")
own = make_needle_docs(corpus, 128, 300, seed=97)
print(f"  its loss on those windows, the answer left out: {prose_loss(net, own):.3f}")
print("the same model given the last 128 tokens of each document:")
for L in (256, 512, 1024):
    cut = last(documents(corpus, L, 300, seed=97), 128)
    print(f"  L = {L:4d}: recall {hits(net, cut).float().mean():.3f}, loss "
          f"{prose_loss(net, cut):.3f}, checks: {check(cut)}")
