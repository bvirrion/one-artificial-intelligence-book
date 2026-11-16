"""The ViT: a class token, learned positions, two encoder blocks of width 32, and one linear
map from the class token to the five kinds of label. Trained on 20,000 scenes (cached run);
accuracy on 2,000 test scenes."""
import runs

if __name__ == "__main__":
    model, run = runs.load("vit", 20_000)
    cfg = model.vit.cfg
    print(f"ViT: patch {cfg.patch}, {cfg.tokens} + 1 tokens, d {cfg.d}, {cfg.layers} blocks,"
          f" {run['params']:,} parameters, {run['seconds'] / 60:.1f} min")
    print("loss " + ", ".join(f"{loss:.2f} at {s}" for s, loss in run["log"][4::5]))
    acc = runs.accuracy(model)
    print("  ".join(f"{k} {v:.1f}%" for k, v in acc.items()))
