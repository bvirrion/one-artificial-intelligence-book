import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import long  # noqa: E402
from project import documents  # noqa: E402

run = long("sparse")
print(f"window of 64 plus the last 8 positions of every block: {run['parameters']:,} parameters")
print("recall on 300 documents of each length:",
      ", ".join(f"{L} {r:.3f}" for L, r in run["recall"].items()))
docs = documents(load_corpus(), 512, 300, seed=97)
code_at = docs.where + 7  # the code's input position: after the seven tokens of " The code is #"
on_cell = code_at % 64 >= 64 - 8
hit = torch.tensor(run["hits"]).bool()
print(f"codes on a summary cell: {int(on_cell.sum())} of {len(hit)}, recall "
      f"{hit[on_cell].float().mean():.3f}; elsewhere {hit[~on_cell].float().mean():.3f}")
print(f"if the cells are read and nothing else: {on_cell.float().mean():.3f} + "
      f"{1 - on_cell.float().mean():.3f} x 0.25 = {on_cell.float().mean() * 0.75 + 0.25:.3f}")
