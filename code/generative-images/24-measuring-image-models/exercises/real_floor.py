"""FID of unseen real images against the reference: a perfect model's FID, by sample count."""
import _path  # noqa: F401
import torch
from lab.genmetrics import fid_from_features
from s01_two_models import HELD, REF, features
from s03_bias import SIZES

ref = features(REF)
for n in SIZES:
    runs = [fid_from_features(ref, features(HELD[torch.randperm(len(HELD),
            generator=torch.Generator().manual_seed(s))[:n]])) for s in range(5)]
    t = torch.tensor(runs)
    print(f"{n:6,} real images: FID {t.mean():5.2f} +- {t.std():4.2f}")
