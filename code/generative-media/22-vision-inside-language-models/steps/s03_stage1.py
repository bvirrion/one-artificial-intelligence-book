"""Stage 1 (cached run): the encoder and the assistant frozen, only the projector's 4,224
parameters train, 400 steps of 32 images with their captions. The loss, and the captions it
writes for 200 test images, graded claim by claim by lab.scenes' own checker."""
from common import FEATURES, TEST
from lab import scenes, vlm


def grade(captions, images):
    """Exact matches and the share of each claim of scenes.check_caption, in %."""
    keys, rows = ("count", "colour", "shape", "size", "place", "all"), []
    for c, im in zip(captions, images, strict=True):
        try:
            rows.append(scenes.check_caption(im, c))
        except ValueError:  # outside the caption grammar: every claim fails
            rows.append(dict.fromkeys(keys, False))
    return {k: 100 * sum(r[k] for r in rows) / len(rows) for k in keys}


if __name__ == "__main__":
    model, tok, run = vlm.vlm("stage1")
    print(f"trained in {run['seconds'] / 60:.1f} min on one thread")
    print("loss " + ", ".join(f"{loss:.2f} at {s}" for s, loss in run["log"][1::3]))
    n = 200
    said = vlm.answer(model, tok, FEATURES[:n], ["describe the image."] * n, max_new=24)
    exact = 100 * sum(s == c for s, c in zip(said, TEST.captions, strict=False)) / n
    print(f"exact caption {exact:.1f}%; claims: " +
          "  ".join(f"{k} {v:.1f}%" for k, v in grade(said, TEST.images[:n]).items()))
    for s, c in list(zip(said, TEST.captions, strict=False))[:3]:
        print(f"  said '{s}'\n  true '{c}'")
