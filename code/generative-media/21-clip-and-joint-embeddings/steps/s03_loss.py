"""The loss on one batch of 8 pairs, untrained: the 8 x 8 matrix of similarities, the loss of
images against captions and of captions against images, and log 8, the loss of a guess."""
import math

import torch
import torch.nn.functional as F
from common import SEEN
from lab import clip_small

if __name__ == "__main__":
    torch.manual_seed(0)
    model = clip_small.ClipModel()
    with torch.no_grad():
        img, txt = model.embed_images(SEEN.images[:8]), model.embed_texts(SEEN.captions[:8])
        logits = model.scale() * img @ txt.T
        target = torch.arange(8)
        rows, cols = F.cross_entropy(logits, target), F.cross_entropy(logits.T, target)
    print("cosine similarity, image i (rows) against caption j:")
    for row in img @ txt.T:
        print("  " + " ".join(f"{v:+.2f}" for v in row.tolist()))
    mean = clip_small.clip_loss(img, txt, model.scale())
    print(f"images -> captions {rows:.3f}, captions -> images {cols:.3f}, mean {mean:.3f};"
          f" log 8 = {math.log(8):.3f}")
