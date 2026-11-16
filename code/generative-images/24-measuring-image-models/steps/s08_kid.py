import torch
from lab.genmetrics import kid
from s01_two_models import REF, features, model_a, model_b
from s03_bias import SEEDS, SIZES


def kid_by_size(make):
    """KID at each sample count: the mean and spread over SEEDS draws of the samples."""
    ref, g, rows = features(REF), torch.Generator().manual_seed(0), []
    for n in SIZES:
        runs = torch.tensor([kid(ref, features(make(n, seed)), g)[0] for seed in range(SEEDS)])
        rows.append((n, float(runs.mean()), float(runs.std())))
    return rows


if __name__ == "__main__":
    a, b = kid_by_size(model_a), kid_by_size(model_b)
    print("samples   KID, model A   model B")
    for (n, ma, sa), (_, mb, sb) in zip(a, b, strict=True):
        print(f"{n:7,}   {ma:5.1f} +- {sa:4.1f}   {mb:5.1f} +- {sb:4.1f}")
