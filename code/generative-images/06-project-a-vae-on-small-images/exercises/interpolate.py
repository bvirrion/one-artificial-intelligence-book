"""Exercise 5: walk in a straight line between the codes of two test images of different classes."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_classifier, fashion_vae
from lab.images import load_fashion
from s07_holes import decode

model, reader = fashion_vae(beta=1.0), fashion_classifier()
_, _, vx, vy = load_fashion()
a, b = vx[vy == 1][:200], vx[vy == 9][:200]  # trousers and ankle boots
with torch.no_grad():
    za, zb = model.encode(a)[0].flatten(1), model.encode(b)[0].flatten(1)
print(" t    reader sure   largest class share")
for t in (0.0, 0.25, 0.5, 0.75, 1.0):
    probs = reader.probs(decode(model, (1 - t) * za + t * zb))
    shares = torch.bincount(probs.argmax(1), minlength=10) / len(probs)
    print(f"{t:4.2f} {(probs.max(1).values >= 0.9).float().mean():11.3f} {shares.max():13.3f}")
