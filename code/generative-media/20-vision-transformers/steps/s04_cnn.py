"""Book 3's small CNN at width 8, about the ViT's size: two blocks of convolution and pooling,
one linear map to the same labels, trained the same way (cached run)."""
import runs

if __name__ == "__main__":
    model, run = runs.load("cnn", 20_000)
    print(f"CNN: {run['params']:,} parameters, {run['seconds'] / 60:.1f} min")
    print("loss " + ", ".join(f"{loss:.2f} at {s}" for s, loss in run["log"][4::5]))
    acc = runs.accuracy(model)
    print("  ".join(f"{k} {v:.1f}%" for k, v in acc.items()))
