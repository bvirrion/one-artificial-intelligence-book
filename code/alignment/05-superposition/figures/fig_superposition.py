"""Write the chart data of ch. 5: the norm of every feature's column at six sparsities (as
s05), the columns of W for five features in two dimensions (as s07), the measured phase
diagram (as s09), and the number of distinct tokens among each BASE block-2 neuron's twenty
strongest contexts (as s13)."""
import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from contexts import neuron_acts  # noqa: E402
from toy import Toy, train  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/05-superposition"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, int) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def norms():
    sparsity = torch.tensor([0.0, 0.7, 0.9, 0.97, 0.99, 0.999])
    model = Toy(instances=len(sparsity), n=20, m=5)
    train(model, sparsity, 0.9 ** torch.arange(20.0))
    nr = model.W.detach().norm(dim=1)
    return [(f, i, nr[i, f].item()) for i in range(len(sparsity)) for f in range(20)]


def columns(sparsity):
    """The stored columns of the best of eight W for five features in two dimensions."""
    model = Toy(instances=8, n=5, m=2, seed=1)
    loss = train(model, sparsity, 1.0)
    W = model.W.detach()[loss.argmin()]
    return [(f, W[0, f].item(), W[1, f].item()) for f in range(5) if W[:, f].norm() > 0.5]


def phase():
    density = torch.tensor([1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01])
    ratio = torch.logspace(-1, 1, 9)
    starts = 8
    d, r, _ = torch.meshgrid(density, ratio, torch.zeros(starts), indexing="ij")
    importance = torch.stack([torch.ones(d.numel()), r.flatten()], 1)
    model = Toy(instances=d.numel(), n=2, m=1)
    loss = train(model, 1 - d.flatten(), importance, steps=3000)
    W = model.W.detach()[:, 0].reshape(len(density), len(ratio), starts, 2).abs()
    best = loss.reshape(len(density), len(ratio), starts).argmin(-1)
    rows = []
    for i in range(len(density)):
        for j in range(len(ratio)):
            w0, w1 = (W[i, j, best[i, j]] > 0.5).tolist()
            rows.append((j, i, 2 if w0 and w1 else 1 if w1 else 0))
    return rows


def distinct():
    model, _ = base_model("base")
    acts, ids, _ = neuron_acts(model.eval(), load_corpus("base"))
    flat, top = ids.reshape(-1), acts.topk(20, dim=0).indices
    tokens = [len(set(flat[top[:, j]].tolist())) for j in range(acts.shape[1])]
    return [(k, tokens.count(k)) for k in range(1, 21)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write("norms.csv", ["feature", "row", "norm"], norms())
    write("square.csv", ["feature", "x", "y"], columns(0.5))
    write("pentagon.csv", ["feature", "x", "y"], columns(0.99))
    write("phase.csv", ["ratio", "density", "kind"], phase())
    write("distinct.csv", ["tokens", "neurons"], distinct())


if __name__ == "__main__":
    main()
