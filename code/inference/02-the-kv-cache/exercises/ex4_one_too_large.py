"""Exercise 4: the cached position one too large. Logits differ from position 0, and the last position is out of
range."""
import torch
from lab.base_model import base_model
from lab.corpus import load_corpus
from lab.kv import KVCache, attend

model, tok = base_model()
w = load_corpus("base").val[:128][None]
with torch.no_grad():
    full = model(w)[0]
cache, worst = KVCache(model.cfg), 0.0
try:
    for t in range(128):
        with torch.no_grad():
            x = model.token(w[:, t:t + 1]) + model.position(torch.tensor([t + 1]))
            for layer, block in enumerate(model.blocks):
                x = x + attend(block.attention, block.norm1(x), cache, layer)
                x = x + block.feed_forward(block.norm2(x))
            worst = max(worst, (model.head(model.norm(x))[0, 0] - full[t]).abs().max().item())
        cache.position += 1
except IndexError as e:
    print(f"at cache position {cache.position}: IndexError: {e}")
print(f"largest logit difference before that: {worst:.2f}")
