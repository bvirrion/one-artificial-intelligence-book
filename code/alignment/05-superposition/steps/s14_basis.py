import torch
import torch.nn.functional as F
from contexts import neuron_acts
from lab.base_model import base_model
from lab.corpus import load_corpus
from toy import Toy, features, train

Q = torch.linalg.qr(torch.randn(5, 5, generator=torch.Generator().manual_seed(0))).Q
toy = Toy(instances=1, n=20, m=5)
train(toy, 0.9, 0.9 ** torch.arange(20.0))
x = features(1, 20, 10_000, 0.9, torch.Generator().manual_seed(1))
with torch.no_grad():
    before = toy(x)
    toy.W.copy_(Q @ toy.W)  # rotate the 5-dimensional hidden space
    change = (toy(x) - before).abs().max()
    print(f"toy model, hidden space rotated: largest change of output {change:.1e}")
model, _ = base_model("base")
model.eval()
_, ids, _ = neuron_acts(model, load_corpus("base"), windows=64)


def loss():
    with torch.no_grad():
        return F.cross_entropy(model(ids[:, :-1]).transpose(1, 2), ids[:, 1:]).item()


ff = model.blocks[2].feed_forward  # Linear(128, 512), GELU, Linear(512, 128)
R = torch.linalg.qr(torch.randn(512, 512, generator=torch.Generator().manual_seed(0))).Q
print(f"BASE, held-out loss: {loss():.3f}")
with torch.no_grad():
    ff[0].weight.copy_(R @ ff[0].weight)  # rotate the 512 neurons before the GELU ...
    ff[0].bias.copy_(R @ ff[0].bias)
    ff[2].weight.copy_(ff[2].weight @ R.T)  # ... and rotate back after it
print(f"BASE, block 2's neurons rotated: {loss():.3f}")
