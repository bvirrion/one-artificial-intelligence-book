"""Write the chart data of ch. 7: the predicted and measured effects of every single-feature
intervention of s12, measured on the real model and with its norms frozen; and the error
share and the features kept for 0.8 of the influence of ten graphs on the world model and ten
on BASE (as s14)."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from base_tc import base_transcoders  # noqa: E402
from freeze import frozen  # noqa: E402
from lab.base_model import base_model  # noqa: E402
from lab.corpus import load_corpus  # noqa: E402
from lab.transcoder import (  # noqa: E402
    attribution_graph,
    error_share,
    intervene,
    predicted_effect,
    prune,
)
from world import world_model, world_transcoders  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/07-transcoders-and-attribution-graphs"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, int) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def scatter():
    model, w = world_model()
    tcs = world_transcoders()
    rows, shares = [], []
    for p in [p for p in w.people if p in w.held][:10]:
        ids = w.prompt(w.two(p))
        answer = w.tok.stoi[w.river_of[w.home[p]]]
        g = attribution_graph(model, tcs, ids, answer)
        shares.append((error_share(g), prune(g).meta["features"]))
        with torch.no_grad():
            clean = model(ids)[0, -1, answer].item()
        for i, (kind, block, pos, j) in enumerate(g.nodes):
            if kind != "feature" or g.values[i] < 0.05:
                continue
            change = {(block, pos, j): 0.0}
            real = intervene(model, tcs, ids, change)[0, -1, answer].item() - clean
            with frozen(model, ids, norms=True, attention=False):
                fixed = intervene(model, tcs, ids, change)[0, -1, answer].item() - clean
            rows.append((predicted_effect(g, change), real, fixed))
    return rows, shares


def base_shares():
    model, _ = base_model("base")
    tcs, val = base_transcoders(), load_corpus("base").val
    starts = torch.randint(len(val) - 17, (10,), generator=torch.Generator().manual_seed(4))
    graphs = [attribution_graph(model.eval(), tcs, val[s : s + 16][None], int(val[s + 16]))
              for s in starts.tolist()]
    return [(error_share(g), prune(g).meta["features"]) for g in graphs]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, world = scatter()
    write("scatter.csv", ["predicted", "measured", "norms_frozen"], rows)
    base = base_shares()
    write("graphs.csv", ["prompt", "world_share", "world_kept", "base_share", "base_kept"],
          [(i, *a, *b) for i, (a, b) in enumerate(zip(world, base, strict=True))])


if __name__ == "__main__":
    main()
