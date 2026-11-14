import torch
import torch.nn.functional as F
from copier import copier, copy_losses, repeats
from lab.corpus import load_corpus
from lab.interp import hooks, run_with_cache

model, _ = copier()
corpus = load_corpus("base")
x, y, spans = repeats(corpus.val, 256, torch.Generator().manual_seed(5))
plain_xy = repeats(corpus.val, 256, torch.Generator().manual_seed(6), share=0.0)[:2]
plain = plain_xy[0]
heads = ["head.0.0", "head.0.1", "head.1.0", "head.1.1"]
_, cache = run_with_cache(model, plain, heads)  # windows without a copy
means = {h: cache[h].mean(0, keepdim=True) for h in heads}  # one mean per position


def mean_ablated(ablate, windows=None):
    fns = {h: lambda t, m=means[h]: m.expand_as(t) for h in ablate}
    with hooks(model, fns):
        if windows is None:
            return copy_losses(model, x, y, spans)[1]  # the second copy's loss
        return F.cross_entropy(model(windows[0]).transpose(1, 2), windows[1]).item()


circuit = ["head.0.0", "head.0.1", "head.1.0"]  # two previous-token heads, one induction
rest = [h for h in heads if h not in circuit]
print(f"whole model:             second copy {mean_ablated([]):.2f} nats")
print(f"circuit ablated:         second copy {mean_ablated(circuit):.2f}   (necessity)")
print(f"everything else ablated: second copy {mean_ablated(rest):.2f}   (sufficiency)")
none, alone, full = mean_ablated(heads), mean_ablated(rest), mean_ablated([])
print(f"all heads ablated:       second copy {none:.2f}")
print(f"share of the copying the circuit alone keeps: {(none - alone) / (none - full):.3f}")
print("text with no copy in it (specificity):")
for ablate in ([], circuit, ["head.1.0"], ["head.0.0", "head.0.1"]):
    name = " + ".join(ablate) or "nothing"
    print(f"  {name:<38} ablated: loss {mean_ablated(ablate, plain_xy):.2f} nats")
