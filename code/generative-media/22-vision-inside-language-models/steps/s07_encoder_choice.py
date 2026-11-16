"""Which vision encoder: ch. 21's CLIP image encoder, trained on captions, against ch. 20's
supervised ViT, trained on labels; both stages trained the same way on each one's features."""
from common import TEST, accuracy, show
from lab import vlm
from vit_runs import load, vit_features

if __name__ == "__main__":
    model, tok, _ = vlm.vlm("stage2")
    print("CLIP encoder     ", end="")
    show(accuracy(model, tok))
    model, tok, run = load()
    print("supervised ViT   ", end="")
    show(accuracy(model, tok, vit_features(TEST.images)))
    print(f"both stages on the ViT: {run['seconds'] / 60:.1f} min")
