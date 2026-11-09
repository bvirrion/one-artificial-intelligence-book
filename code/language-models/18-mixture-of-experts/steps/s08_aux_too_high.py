import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from moe import MOE, make, run, trained  # noqa: E402

corpus, g = load_corpus(), torch.Generator().manual_seed(0)
x, y = batch(corpus.val, 64, 64, g)
print(f"dense: val {run(1, ff_mult=4)['val']:.3f}; "
      f"a uniform router's largest probability is {1 / 16:.4f}")
for coef in (0.01, 10.0):
    spec = {**MOE, "aux_coef": coef}
    model, probs = trained(1, **spec), []
    for block in model.blocks:
        block.feed_forward.register_forward_pre_hook(
            lambda m, inp, probs=probs: probs.append(m.router(inp[0]).softmax(-1)))
    with torch.no_grad():
        model(x)
    print(f"coefficient {coef:g}: val {run(1, **spec)['val']:.3f}")
    for layer, p in enumerate(probs):
        p = p.flatten(0, 1)
        top = p.topk(2, dim=-1).values
        first = (top[:, 0] / top.sum(-1)).mean()
        e, ids = p.argmax(-1), x.flatten()  # does a token always go to the same expert?
        same = sum(torch.bincount(e[ids == t]).max() for t in ids.unique()) / len(ids)
        print(f"  layer {layer + 1}: largest probability {p.max(-1).values.mean():.3f}, "
              f"weights {first:.2f} / {1 - first:.2f}, same first expert {same:.0%}")
    torch.manual_seed(1)
    fresh = make(spec)  # the first step: which gradient leads?
    ce = F.cross_entropy(fresh(x).flatten(0, 1), y.flatten())
    norms = []
    for loss in (ce, fresh.aux()):
        grads = torch.autograd.grad(loss, list(fresh.parameters()), retain_graph=True,
                                    allow_unused=True)  # the head has no part in the term
        norms.append(sum((t ** 2).sum() for t in grads if t is not None).sqrt())
    print(f"  gradient norm at step 0: cross-entropy {norms[0]:.3f}, "
          f"balancing term {norms[1]:.3f}")
