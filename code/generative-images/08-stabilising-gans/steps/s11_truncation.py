import math

import torch
from lab.genmetrics import fid_from_features
from lab.genzoo import fashion_classifier
from lab.images import load_fashion
from s10_style import Z, trained


def truncated(G, w_avg, z, psi):
    """Pull every style vector toward the mean style: psi = 1 is the model, 0 its mean."""
    w = w_avg + psi * (G.mapping(z) - w_avg)
    return G.synthesise([w, w, w])


if __name__ == "__main__":
    G, w_avg, _ = trained()
    reader, test = fashion_classifier(), load_fashion()[2][:500]
    reference = reader.embed(test)
    z = torch.randn(500, Z, generator=torch.Generator().manual_seed(4))
    print(" psi  reader sure  classes (>= 5 of 500)  class entropy  feature spread  Frechet")
    for psi in (1.0, 0.7, 0.5, 0.25, 0.0):
        with torch.no_grad():
            x = truncated(G, w_avg, z, psi)
            probs, feats = reader.probs(x), reader.embed(x)
        counts = torch.bincount(probs.argmax(1), minlength=10).double()
        share = counts[counts > 0] / 500
        entropy = -(share * share.log2()).sum().item()
        sure = (probs.max(1).values >= 0.9).float().mean().item()
        print(f"{psi:4.2f} {sure:12.3f} {int((counts >= 5).sum()):22d} {entropy:9.2f} bits"
              f" {feats.std(0).mean():15.3f} {fid_from_features(reference, feats):8.2f}")
    print(f"real test images: class entropy at most log2(10) = {math.log2(10):.2f} bits")
