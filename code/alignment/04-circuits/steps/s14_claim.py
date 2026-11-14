import torch
from copier import copier, copy_losses, repeats
from lab.corpus import load_corpus
from lab.interp import hooks, run_with_cache

model, _ = copier()
corpus = load_corpus("base")
x, y, spans = repeats(corpus.val, 256, torch.Generator().manual_seed(5))
plain = repeats(corpus.val, 256, torch.Generator().manual_seed(6), share=0.0)[0]
heads = ["head.0.0", "head.0.1", "head.1.0", "head.1.1"]
_, cache = run_with_cache(model, plain, heads)  # windows without a copy
means = {h: cache[h].mean(0, keepdim=True) for h in heads}  # one mean per position


def mean_ablated(ablate):
    fns = {h: lambda t, m=means[h]: m.expand_as(t) for h in ablate}
    with hooks(model, fns):
        return copy_losses(model, x, y, spans)[1]  # the second copy's loss


circuit = ["head.0.0", "head.0.1", "head.1.0"]  # two previous-token heads, one induction
rest = [h for h in heads if h not in circuit]
print(f"whole model:             second copy {mean_ablated([]):.2f} nats")
print(f"circuit ablated:         second copy {mean_ablated(circuit):.2f}   (necessity)")
print(f"everything else ablated: second copy {mean_ablated(rest):.2f}   (sufficiency)")
none, alone, full = mean_ablated(heads), mean_ablated(rest), mean_ablated([])
print(f"all heads ablated:       second copy {none:.2f}")
print(f"share of the copying the circuit alone keeps: {(none - alone) / (none - full):.3f}")
