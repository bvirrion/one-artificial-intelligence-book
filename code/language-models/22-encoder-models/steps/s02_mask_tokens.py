import sys
from pathlib import Path

import torch
from lab.corpus import batch, load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from encoder import IGNORE, MASK, mask_tokens  # noqa: E402

corpus = load_corpus()
tok = corpus.tok
g = torch.Generator().manual_seed(3)
x, _ = batch(corpus.val, 32, 1, g)
inputs, labels = mask_tokens(x, 0.15, g)
show = lambda ids: "".join("_" if i == MASK else tok.decode([i]) for i in ids)  # noqa: E731
print("text  ", repr(tok.decode(x[0].tolist())))
print("input ", repr(show(inputs[0].tolist())))
print("target", [tok.decode([t]) for t in labels[0].tolist() if t != IGNORE])
x, _ = batch(corpus.train, 64, 512, g)
inputs, labels = mask_tokens(x, 0.15, g)
chosen = labels != IGNORE
print(f"over {x.numel():,} tokens: {chosen.float().mean():.4f} chosen; of those,"
      f" {(inputs[chosen] == MASK).float().mean():.3f} masked,"
      f" {(inputs[chosen] == x[chosen]).float().mean():.3f} unchanged")
