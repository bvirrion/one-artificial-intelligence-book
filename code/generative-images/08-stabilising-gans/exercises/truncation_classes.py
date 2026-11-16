"""Exercise 8: which classes the truncation trick removes first: the reader's class counts among
500 samples of the style generator as psi falls."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_classifier
from s10_style import Z, trained
from s11_truncation import truncated

NAMES = ("T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag",
         "boot")
G, w_avg, _ = trained()
reader = fashion_classifier()
z = torch.randn(500, Z, generator=torch.Generator().manual_seed(4))
print(" psi  " + " ".join(f"{n[:7]:>7s}" for n in NAMES))
for psi in (1.0, 0.7, 0.5, 0.25, 0.0):
    with torch.no_grad():
        labels = reader.probs(truncated(G, w_avg, z, psi)).argmax(1)
    counts = torch.bincount(labels, minlength=10)
    print(f"{psi:4.2f}  " + " ".join(f"{int(c):7d}" for c in counts))
