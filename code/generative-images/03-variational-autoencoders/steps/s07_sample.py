import torch
from lab.genmetrics import nearest_distance
from s01_ae_recall import fashion
from s05_train import trained


def sharpness(x):
    """Mean absolute difference between horizontally neighbouring pixels."""
    return x.view(-1, 28, 28).diff(dim=2).abs().mean().item()


if __name__ == "__main__":
    tx, _, vx, _ = fashion()
    model, _ = trained()
    with torch.no_grad():
        recon = model.reconstruct(vx[:1000])
        prior = model.generate(1000, torch.Generator().manual_seed(1))
    print("                  nearest training image  sharpness")
    for name, x in (("test images", vx[:1000]), ("reconstructions", recon),
                    ("prior samples", prior)):
        d = nearest_distance(x, tx)[0].median()
        print(f"{name:16s}  {d:22.2f}  {sharpness(x):9.4f}")
