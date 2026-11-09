import sys
from pathlib import Path

import torch
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import long, model  # noqa: E402
from project import documents  # noqa: E402

run = long("window")
print(f"sliding window of 64, the same training: {run['parameters']:,} parameters")
print("recall during training:", " ".join(f"{r:.2f}" for _, r, _, _ in run["curve"]))
print("recall on 300 documents of each length:",
      ", ".join(f"{L} {r:.3f}" for L, r in run["recall"].items()))
corpus = load_corpus()
docs = documents(corpus, 512, 300, seed=97)
print(f"the nearest code is {int(docs.back.min())} tokens back; two blocks reach "
      f"{2 * 64 - 2} at most")
net = model("long", "window").eval()
with torch.no_grad():
    said = torch.cat([net(docs.x[i : i + 50])[:, -2].argmax(-1) for i in range(0, 300, 50)])
for what, ids in (("its answers", said), ("the codes", docs.answers)):
    print(f"{what + ':':12s}", ", ".join(f"{corpus.tok.decode([int(t)])!r} {int((ids == t).sum())}"
                                         for t in ids.unique()))
