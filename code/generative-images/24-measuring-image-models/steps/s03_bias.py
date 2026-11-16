import torch
from lab.genmetrics import fid_from_features
from s01_two_models import REF, features, model_a, model_b

SIZES = (250, 500, 1000, 2000, 5000, 10_000)
SEEDS = 5


def fid_by_size(make):
    """FID at each sample count, the mean and spread over SEEDS draws of the samples."""
    ref, rows = features(REF), []
    for n in SIZES:
        runs = torch.tensor([fid_from_features(ref, features(make(n, seed))) for seed in
                             range(SEEDS)])
        rows.append((n, float(runs.mean()), float(runs.std())))
    return rows


if __name__ == "__main__":
    a, b = fid_by_size(model_a), fid_by_size(model_b)
    print("samples   model A        model B")
    for (n, ma, sa), (_, mb, sb) in zip(a, b, strict=True):
        print(f"{n:7,}   {ma:5.1f} +- {sa:3.1f}   {mb:5.1f} +- {sb:3.1f}")
