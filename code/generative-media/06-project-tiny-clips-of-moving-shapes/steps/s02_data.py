"""Data and captions: words to ids, two pairs held out of training, and clips for a caption."""
from collections import Counter

import numpy as np
import torch
from lab import clips
from s01_spec import NAMES, STEP, clean, parse, real_clips

WORDS = ("<pad>",) + NAMES + ("square", "disc", "triangle") + tuple(STEP)  # 12 words
HELD_OUT = {("green", "up"), ("yellow", "left")}  # never in a training caption
SEEN = ["red square right, blue disc up", "blue disc left, yellow square down",
        "green disc right, red square down", "yellow disc up, green square right",
        "red disc down, yellow square right", "blue square down, green disc left",
        "yellow square right, blue disc left", "green square down, red disc up"]
UNSEEN = ["green square up, red disc right", "green disc up, blue square down",
          "yellow square left, red disc down", "yellow disc left, blue square up",
          "red square right, green disc up", "blue disc down, yellow square left",
          "green square up, yellow disc right", "yellow disc left, green square down"]


def ids(captions, length=9):
    """Captions -> (n, length) long word ids, 0 after the last word."""
    out = torch.zeros(len(captions), length, dtype=torch.long)
    for i, caption in enumerate(captions):
        words = [WORDS.index(w) for w in caption.replace(",", "").split()]
        out[i, :len(words)] = torch.tensor(words)
    return out


def held_out(caption):
    return any((colour, head) in HELD_OUT for colour, _, head in parse(caption))


def training_set(n=8192, seed=0):
    """n clean clips (uint8, 400 MB for 8,192) whose captions hold no held-out pair, made 1,024
    at a time into one tensor."""
    out, captions, chunk = torch.empty(n, 16, 3, 32, 32, dtype=torch.uint8), [], 0
    while len(captions) < n:
        video, words = real_clips(1024, seed * 1000 + chunk)
        keep = [i for i, c in enumerate(words) if not held_out(c)][:n - len(captions)]
        out[len(captions):len(captions) + len(keep)] = video[keep]
        captions += [words[i] for i in keep]
        chunk += 1
    return out, captions


def clips_for(caption, n, seed):
    """n clean clips that show this caption (drawn until the shapes and colours match)."""
    want, rng, out = parse(caption), np.random.default_rng(seed), []
    while len(out) < n:
        c = clips.make_clip(int(rng.integers(2**31)), objects=2, occluder=True,
                            radius=(2.5, 3.5), speed=(0.75, 1.25),
                            shapes=tuple(dict.fromkeys(s for _, s, _ in want)),
                            colours=tuple(dict.fromkeys(c for c, _, _ in want)),
                            directions=[h for _, _, h in want])
        if [(colour, shape, h) for shape, colour, h in c.shapes] == want and clean(c):
            out.append((c.video * 255).round().astype(np.uint8))
    return torch.from_numpy(np.stack(out))


if __name__ == "__main__":
    video, captions = training_set()
    print(f"{len(captions)} training clips {tuple(video.shape[1:])}, "
          f"{len(set(captions))} different captions")
    pairs = Counter((colour, head) for c in captions for colour, _, head in parse(c))
    print("green up:", pairs["green", "up"], "  yellow left:", pairs["yellow", "left"],
          "  green right:", pairs["green", "right"], "  red up:", pairs["red", "up"])
    print(SEEN[0], "->", ids(SEEN[:1])[0].tolist())
    print(UNSEEN[0], "->", ids(UNSEEN[:1])[0].tolist())
    print("clips for one caption:", tuple(clips_for(UNSEEN[0], 64, seed=3).shape))
