"""How many draws of 500 samples separate model A from model B by FID, with a paired test?"""
import _path  # noqa: F401
import torch
from lab.genmetrics import fid_from_features
from s01_two_models import REF, features, model_a, model_b
from scipy.stats import ttest_rel

ref = features(REF)
a = [fid_from_features(ref, features(model_a(500, s))) for s in range(20)]
b = [fid_from_features(ref, features(model_b(500, s))) for s in range(20)]
d = torch.tensor(a) - torch.tensor(b)
print(f"20 draws of 500: A - B = {d.mean():.2f} +- {d.std():.2f}; A worse in {(d > 0).sum()} of 20")
for n in (5, 10, 20):
    print(f"first {n:2} draws: paired t-test p = {ttest_rel(a[:n], b[:n]).pvalue:.3f}")
