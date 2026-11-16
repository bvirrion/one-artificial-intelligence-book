"""Exercise 6: a straight line between two noise vectors, through the trained DCGAN."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_classifier
from s08_dcgan import Z, trained

G, reader = trained()[0], fashion_classifier()
g = torch.Generator().manual_seed(6)
a, b = torch.randn(200, Z, generator=g), torch.randn(200, Z, generator=g)
print(" t    reader sure   classes kept from t = 0   mean pixel")
with torch.no_grad():
    start = reader.probs(G(a)).argmax(1)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = G((1 - t) * a + t * b)
        probs = reader.probs(x)
        sure = (probs.max(1).values >= 0.9).float().mean()
        kept = (probs.argmax(1) == start).float().mean()
        print(f"{t:4.2f} {sure:11.3f} {kept:24.3f} {x.mean():12.3f}")
