"""Augmentation at the smallest size: mirror images with their labels, shift by a pixel. How
much of the gap at 800 scenes it closes, for each model."""
import runs

if __name__ == "__main__":
    print("800 scenes      ViT     CNN     ViT - CNN")
    for aug in (False, True):
        v, c = (runs.accuracy(runs.load(kind, 800, aug)[0])["mean"] for kind in ("vit", "cnn"))
        label = "augmented" if aug else "as drawn"
        print(f"{label:<12}  {v:5.1f}%  {c:5.1f}%   {v - c:+6.1f}")
