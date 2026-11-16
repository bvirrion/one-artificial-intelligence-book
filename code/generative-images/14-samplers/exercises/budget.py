"""Weekend problem: four samplers at 5 to 201 calls on the ring (sliced Wasserstein) and
on the digits (Frechet distance on the classifier's features)."""
import _path  # noqa: F401
import torch
from lab.genmetrics import fid_from_features, sliced_wasserstein
from s01_baseline import RING, trained
from s07_digits import TRAIN, digit_models
from s08_crossing import SAMPLERS, run

ring, (digits, clf) = trained(), digit_models()
truth = RING.sample(4000, torch.Generator().manual_seed(99))
for calls in (5, 11, 21, 51, 101, 201):
    for name in SAMPLERS:
        g = torch.Generator().manual_seed(1)
        a = run(name, ring, torch.randn(4000, 2, generator=g), calls)
        b = run(name, digits, torch.randn(700, 64, generator=g), calls)
        sw = sliced_wasserstein(a, truth, torch.Generator().manual_seed(7))
        with torch.no_grad():
            fd = fid_from_features(clf[:2](TRAIN[:700]), clf[:2](b))
        print(f"{calls:3d} calls, {name:18s}: ring SW {sw:.3f}, digits Frechet {fd:6.2f}")
