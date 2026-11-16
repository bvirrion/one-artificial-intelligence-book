"""Exercise 4: move the dead code of s01 onto a random point, then run k-means again."""
import _path  # noqa: F401
import torch
from lab.toy2d import sample
from s01_quantise import lloyd, quantise, report

z = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()
codebook = lloyd(z, torch.randn(8, 2, generator=torch.Generator().manual_seed(1)), 20)
for attempt in range(3):
    counts = torch.bincount(quantise(z, codebook)[1], minlength=8)
    dead = (counts == 0).nonzero().flatten()
    print(f"round {attempt}: dead codes {dead.tolist()}")
    if len(dead) == 0:
        break
    pick = torch.randint(len(z), (len(dead),), generator=torch.Generator().manual_seed(attempt))
    codebook[dead] = z[pick]
    codebook = lloyd(z, codebook, 20)
    report(f"after reset {attempt}", z, codebook)
