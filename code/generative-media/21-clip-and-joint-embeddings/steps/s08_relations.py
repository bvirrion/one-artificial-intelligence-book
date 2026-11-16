"""Relations: each two-object test scene against its caption and against the same caption with
the relation turned round ('left of' for 'right of', 'above' for 'below'), and with the two
objects swapped. Which caption is nearer? Chance is 50 %."""
import torch
from common import SEEN
from lab import clip_small

TURN = {"left of": "right of", "right of": "left of", "above": "below", "below": "above"}


def turned(caption):
    for a, b in TURN.items():
        if f" {a} " in caption:
            return caption.replace(f" {a} ", f" {b} ")
    raise ValueError(caption)


def swapped(caption):
    for rel in TURN:
        if f" {rel} " in caption:
            left, right = caption.split(f" {rel} ")
            return f"{right} {rel} {left}"
    raise ValueError(caption)


if __name__ == "__main__":
    model = clip_small.clip_model("learned")[0]
    two = [i for i, o in enumerate(SEEN.objects) if len(o) == 2]
    caps = [SEEN.captions[i] for i in two]
    with torch.no_grad():
        img = model.embed_images(SEEN.images[two])
        true = (img * model.embed_texts(caps)).sum(1)
        for label, f in (("relation turned", turned), ("objects swapped", swapped)):
            other = (img * model.embed_texts([f(c) for c in caps])).sum(1)
            print(f"{label}: the true caption is nearer for"
                  f" {100 * (true > other).float().mean():.1f}% of {len(two)} scenes")
