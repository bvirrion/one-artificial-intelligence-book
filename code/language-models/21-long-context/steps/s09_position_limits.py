import sys
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.needle import hits, make_needle_docs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import weights  # noqa: E402
from longctx import build, loss_by_position, retarget  # noqa: E402

base, tok = base_model("base")  # learned positions, a table of 128 rows
try:
    base(torch.zeros(1, 129, dtype=torch.long))
except IndexError as e:
    print(f"base model, 129 tokens: IndexError: {e}")
corpus = load_corpus()
short = build("full", 64)
short.load_state_dict(weights("short"))  # rotary positions, trained at T = 64
print("the short model at longer windows, untrained   recall   prose 0-63   prose 64 on")
for T in (64, 128, 256, 512):
    docs = make_needle_docs(corpus, T, 200, seed=98)
    for scale in (1.0, 64 / T) if T > 64 else (1.0,):
        model = retarget(short, T, scale)
        prose = loss_by_position(model, corpus.val, T)
        far = f"{prose[64:].mean():12.4f}" if T > 64 else f"{'-':>12s}"
        recall = hits(model, docs).float().mean()
        print(f"  T = {T:3d}, positions x {scale:5.3f}                "
              f"{recall:6.3f}   {prose[:64].mean():10.4f}   {far}")
