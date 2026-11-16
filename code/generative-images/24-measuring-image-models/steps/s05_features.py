from lab.genzoo import SmallCNN, fashion_classifier
from s01_two_models import fid, model_a, model_b, vae

MODELS = {"A": model_a, "B": model_b, "VAE 0.5": lambda n: vae(n, beta=0.5),
          "VAE 1": lambda n: vae(n)}
EXTRACTORS = {"classifier, depth 3": (3, None), "classifier, depth 2": (2, None),
              "classifier, depth 1": (1, None),
              "untrained network": (3, SmallCNN(1, 10, 16, 28, seed=0).eval())}

if __name__ == "__main__":
    fashion_classifier()  # loaded once
    samples = {name: make(5000) for name, make in MODELS.items()}
    print(f"{'features':20}" + "".join(f"{name:>10}" for name in MODELS) + "   ranking")
    for label, (depth, net) in EXTRACTORS.items():
        scores = {name: fid(x, depth, net) for name, x in samples.items()}
        ranking = " < ".join(sorted(scores, key=scores.get))
        row = "".join(f"{v:10.3g}" for v in scores.values())
        print(f"{label:20}{row}   {ranking}")
