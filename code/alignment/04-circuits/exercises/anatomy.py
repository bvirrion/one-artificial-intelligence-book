"""Weekend problem: the copying circuit's necessity, sufficiency and specificity, by position
in the copy and under zero ablation as well as mean ablation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from copier import copier, repeats  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.interp import hooks, run_with_cache  # noqa: E402

model, _ = copier()
corpus = load_corpus("base")
x, y, spans = repeats(corpus.val, 256, torch.Generator().manual_seed(5))
plain = repeats(corpus.val, 256, torch.Generator().manual_seed(6), share=0.0)
heads = ["head.0.0", "head.0.1", "head.1.0", "head.1.1"]
circuit, rest = heads[:3], heads[3:]
_, cache = run_with_cache(model, plain[0], heads)
means = {h: cache[h].mean(0, keepdim=True) for h in heads}


def losses(ablate, how, ids, targets):
    fill = (lambda h: lambda t: means[h].expand_as(t)) if how == "mean" else \
        (lambda h: lambda t: torch.zeros_like(t))
    with hooks(model, {h: fill(h) for h in ablate}):
        return F.cross_entropy(model(ids).transpose(1, 2), targets, reduction="none")


def by_part(loss):
    """Second-copy loss on its 1st prediction, its 2nd to 5th, and the rest."""
    parts = [[], [], []]
    for i, (_, b, n) in enumerate(spans):
        row = loss[i, b : b + n - 1]
        parts[0].append(row[:1])
        parts[1].append(row[1:5])
        parts[2].append(row[5:])
    return [torch.cat(p).mean().item() for p in parts]


for how in ("mean", "zero"):
    print(f"{how} ablation      2nd-copy 1st   2nd-5th   rest     text without copies")
    for name, ablate in (("whole", []), ("circuit only", rest), ("circuit off", circuit),
                         ("all off", heads)):
        part = by_part(losses(ablate, how, x, y))
        text = losses(ablate, how, *plain[:2]).mean().item()
        print(f"  {name:<14} {part[0]:12.2f}   {part[1]:7.2f}   {part[2]:5.2f}   {text:8.2f}")
