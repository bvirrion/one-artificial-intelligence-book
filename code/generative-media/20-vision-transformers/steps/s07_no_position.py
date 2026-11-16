"""The ViT with no position embedding, trained on 20,000 scenes (cached run): accuracy by kind
against the ViT with positions, and against always giving each kind's commonest answer."""
import runs
import torch

if __name__ == "__main__":
    rows = [("positions", runs.load("vit", 20_000)[0]),
            ("no positions", runs.load("vit", 20_000, positions=False)[0])]
    print("ViT            " + "  ".join(f"{k:>8}" for k in runs.KINDS))
    for label, model in rows:
        acc = runs.accuracy(model)
        print(f"{label:<13}  " + "  ".join(f"{acc[k]:7.1f}%" for k in runs.KINDS))
    labels = runs.TEST[1]
    common = [100 * float(torch.bincount(y[y >= 0]).max() / (y >= 0).sum()) for y in labels.T]
    print(f"{'commonest':<13}  " + "  ".join(f"{a:7.1f}%" for a in common))
