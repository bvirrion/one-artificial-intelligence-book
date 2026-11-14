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
        return copy_losses(model, x, y, spans)


print("heads mean-ablated       first copy   second copy")
for ablate in ([], *[[h] for h in heads], ["head.0.0", "head.0.1"]):
    first, second = mean_ablated(ablate)
    name = " + ".join(ablate) or "none"
    print(f"{name:<22} {first:10.2f}   {second:11.2f}")
