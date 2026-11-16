"""The two encoders: chapter 20's ViT for images, a transformer of the same width over caption
words, each projected to 32 numbers and normalised."""
import torch
from common import SEEN
from lab import clip_small

if __name__ == "__main__":
    torch.manual_seed(0)
    model = clip_small.ClipModel()
    for name, part in (("image encoder", model.image), ("text encoder", model.text)):
        print(f"{name}: {sum(p.numel() for p in part.parameters()):,} parameters")
    img = model.embed_images(SEEN.images[:4])
    txt = model.embed_texts(SEEN.captions[:4])
    print(f"embeddings: images {tuple(img.shape)}, captions {tuple(txt.shape)},"
          f" norms {img.norm(dim=1).mean():.3f} and {txt.norm(dim=1).mean():.3f}")
    print(f"logit scale at the start: {model.scale():.2f} = 1 / 0.07")
