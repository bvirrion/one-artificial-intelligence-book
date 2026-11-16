"""The modality gap: mean cosine between image embeddings, between caption embeddings, and
between images and captions, matched and unmatched, on 1,000 test pairs."""
import torch
from common import SEEN
from lab import clip_small

if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    with torch.no_grad():
        img, txt = model.embed_images(SEEN.images), model.embed_texts(SEEN.captions)
    off = ~torch.eye(len(img), dtype=torch.bool)
    rows = (("image with image", (img @ img.T)[off]),
            ("caption with caption", (txt @ txt.T)[off]),
            ("image with its caption", (img * txt).sum(1)),
            ("image with other captions", (img @ txt.T)[off]))
    for label, values in rows:
        print(f"{label:<26} {values.mean():+.3f}")
    gap = (img.mean(0) - txt.mean(0)).norm()
    print(f"distance between the two means: {gap:.3f}")
