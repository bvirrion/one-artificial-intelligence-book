"""Precision and recall of model B and of the VAE with k = 3, 5 and 10 neighbours."""
import _path  # noqa: F401
from lab.genmetrics import precision_recall
from s01_two_models import REF, features, model_b, vae

real = features(REF[:5000])
for name, x in (("model B", model_b(5000)), ("VAE", vae(5000))):
    f = features(x)
    for k in (3, 5, 10):
        p, r = precision_recall(real, f, k)
        print(f"{name}, k = {k:2}: precision {p:.3f}, recall {r:.3f}")
