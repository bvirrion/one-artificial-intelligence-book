"""The pairs: lab.scenes images with their captions, 20,000 for training with six colour-shape
combinations held out, and two test sets of 1,000, of seen and of held-out combinations."""
from collections import Counter

from common import SEEN, UNSEEN
from lab import clip_small, scenes

if __name__ == "__main__":
    train = scenes.make_scenes(20_000, 21_000, exclude=clip_small.HELD_OUT)
    held = ", ".join(f"{c} {s}" for c, s in clip_small.HELD_OUT)
    print(f"held out of training: {held}")
    for label, data in (("train", train), ("test, seen", SEEN), ("test, held out", UNSEEN)):
        n_obj = Counter(len(o) for o in data.objects)
        distinct = len(set(data.captions))
        print(f"{label:<15} {len(data.captions):6,d} pairs, {distinct:6,d} distinct captions,"
              f" {n_obj[1]:6,d} with one object, {n_obj[2]:6,d} with two")
    print(f"e.g. '{UNSEEN.captions[0]}'; '{UNSEEN.captions[1]}'")
