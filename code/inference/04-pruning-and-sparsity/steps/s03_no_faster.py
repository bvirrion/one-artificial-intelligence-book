import copy
import io
import time

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.quant import matrices

model, tok = base_model()
val = load_corpus("base").val[:65_537]  # 512 windows of 128, as in chapter 3


def prune(model, sparsity):
    """A copy with the smallest share `sparsity` of all matrix weights, by magnitude, set to 0; and the masks."""
    out = copy.deepcopy(model)
    weights = torch.cat([p.detach().abs().flatten() for _, p in matrices(out)])
    threshold = weights.kthvalue(int(sparsity * len(weights))).values if sparsity > 0 else -1.0
    masks = {}
    with torch.no_grad():
        for name, p in matrices(out):
            masks[name] = p.abs() > threshold
            p.mul_(masks[name])
    return out, masks


def zeros(model):
    """The share of matrix weights that are exactly 0."""
    counts = [((p == 0).sum().item(), p.numel()) for _, p in matrices(model)]
    return sum(z for z, _ in counts) / sum(n for _, n in counts)


def best_ms(models, rounds=6):
    """Best time of a forward pass over 8 windows of 128 tokens, a prefill of 1,024, for each model. They are timed
    in turn, so that a change in the machine's load hits all of them alike."""
    x = val[: 8 * 128].view(8, 128)
    best = {key: float("inf") for key in models}
    with torch.no_grad():
        for _ in range(rounds):
            for key, m in models.items():
                start = time.perf_counter()
                m(x)
                best[key] = min(best[key], time.perf_counter() - start)
    return {key: 1000 * t for key, t in best.items()}


torch.set_num_threads(1)
models = {sparsity: prune(model, sparsity)[0] for sparsity in (0.0, 0.5, 0.9)}
times = best_ms(models)
print("sparsity  zeros   ms per prefill  file bytes")
for sparsity, pruned in models.items():
    file = io.BytesIO()
    torch.save(pruned.state_dict(), file)
    print(f"{sparsity:8.0%}  {zeros(pruned):5.1%}  {times[sparsity]:14.2f}  {file.getbuffer().nbytes:,}")
