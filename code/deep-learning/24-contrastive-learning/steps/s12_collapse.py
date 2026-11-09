import torch
from s01_views import augment, textures
from s02_matrix import similarities
from s04_train import codes, trained
from s05_probe import probe
from torch.nn import functional as F


def positives_only(z, temperature=0.2):
    """InfoNCE without its denominator: pull each pair together, push nothing apart."""
    z = F.normalize(z, dim=1)
    n = len(z) // 2
    return -(z[:n] * z[n:]).sum(1).mean() / temperature


if __name__ == "__main__":
    f, h, record = trained(loss="s12_collapse:positives_only", steps=300)
    last = record["losses"][-1]
    print(f"loss after 300 steps {last:.4f}; the best possible is {-1 / 0.2:.4f}")
    x, _ = textures(4, seed=0)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        s = similarities(h(f(torch.cat([augment(x, g), augment(x, g)]))))
    print(f"8 views of 4 images: smallest similarity {s.min():.4f}")
    spread = codes(f, textures(1_000, seed=1)[0]).std(0)
    print(f"encoder outputs: largest spread across images {spread.max():.2e}")
    print(f"probe {probe(f):.3f}")
