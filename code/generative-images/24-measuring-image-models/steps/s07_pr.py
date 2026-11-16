from lab.genmetrics import precision_recall
from s01_two_models import REF, features, model_a, model_b, vae

TAUS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5)

if __name__ == "__main__":
    real = features(REF[:5000])
    print("latent scale  precision  recall    (chapter 6's VAE, 5,000 samples, k = 3)")
    for tau in TAUS:
        p, r = precision_recall(real, features(vae(5000, tau=tau)))
        print(f"{tau:12.2f}  {p:9.3f}  {r:6.3f}")
    for name, make in (("model A", model_a), ("model B", model_b)):
        p, r = precision_recall(real, features(make(5000)))
        print(f"{name}: precision {p:.3f}, recall {r:.3f}")
