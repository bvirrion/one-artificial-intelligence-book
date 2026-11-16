import torch
from lab.toy2d import sample
from s01_quantise import quantise
from s02_no_grad import TinyVQ, train


def straight_through(z, q):
    """Forward: the code q. Backward: the gradient of q copied unchanged onto z."""
    return z + (q - z).detach()


class StraightThroughVQ(TinyVQ):
    def forward(self, x):
        z = self.enc(x)
        q, _ = quantise(z, self.codebook)
        return self.dec(straight_through(z, q))


if __name__ == "__main__":
    x = sample("ring8", 2000, torch.Generator().manual_seed(0)).float()
    model = train(StraightThroughVQ(), x)
    _, idx = quantise(model.enc(x), model.codebook)
    print("codes used:", len(idx.unique()), "of 8")
