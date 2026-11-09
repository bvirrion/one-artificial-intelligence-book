import sys
from pathlib import Path

import torch
from lab.base_model import full_loss
from lab.corpus import load_corpus

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from alt import CFG, Streamer, trained  # noqa: E402

N, d = CFG.layers, CFG.d
print("tokens   attention cache   selective state   rwkv state   (float32 bytes)")
for T in (64, 1_024, 65_536):
    print(f"{T:6,} {2 * N * d * T * 4:17,} {N * d * 8 * 4:17,} {N * 4 * d * 4:12,}")

corpus = load_corpus()
model = trained(1, "selective")
ids = corpus.val[:256]
stream = Streamer(model)
logits = torch.stack([stream.next_logits(int(i)) for i in ids])
with torch.no_grad():
    gap = (logits - model(ids[None])[0]).abs().max().item()
print(f"\n256 tokens one at a time against all at once: largest difference {gap:.1e}")
for T in (64, 256, 1024):
    val = full_loss(model, corpus.val, block_size=T)
    print(f"selective, trained at 64, val in windows of {T:4d}: {val:.3f}")
