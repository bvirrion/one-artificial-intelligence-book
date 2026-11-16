"""Exercise 5: the perceptron GAN of s08 with a minibatch standard deviation feature in its
discriminator, same seed and steps; audited by classes and within-class spread."""
import _path  # noqa: F401
import torch
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from s05_fixes import MinibatchStd
from s08_images import Z, class_audit
from s09_hidden import spread
from torch import nn
from torch.nn.functional import logsigmoid

torch.manual_seed(0)
G = nn.Sequential(nn.Linear(Z, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                  nn.Linear(256, 784), nn.Sigmoid())
D = nn.Sequential(nn.Linear(784, 256), nn.LeakyReLU(0.2), MinibatchStd(), nn.Linear(257, 256),
                  nn.LeakyReLU(0.2), nn.Linear(256, 1))
opt_g, opt_d = (torch.optim.Adam(m.parameters(), 2e-4, betas=(0.5, 0.999)) for m in (G, D))
tx, ty, vx, vy = load_fashion()
x, g = tx.flatten(1), torch.Generator().manual_seed(0)
for _ in range(3000):
    real = x[torch.randint(len(x), (64,), generator=g)]
    fake = G(torch.randn(64, Z, generator=g))
    opt_d.zero_grad()
    (-logsigmoid(D(real)).mean() - logsigmoid(-D(fake.detach())).mean()).backward()
    opt_d.step()
    opt_g.zero_grad()
    (-logsigmoid(D(fake)).mean()).backward()
    opt_g.step()
clf = fashion_classifier()
with torch.no_grad():
    probe = torch.randn(2000, Z, generator=torch.Generator().manual_seed(9))
    samples = G(probe).view(-1, 1, 28, 28)
classes, share, counts = class_audit(samples, clf)
s = spread(samples, clf, vx[2000:4000], vy[2000:4000])
cells = ["-" if v is None else f"{v:.2f}" for v in s]
print(f"minibatch std: classes {classes}, sure {share:.3f}, per class {counts.tolist()}")
print("spread", " ".join(cells))
