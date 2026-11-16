"""What it cannot do, measured: scenes of three objects, for counting and for relations, and
the same questions in words it was never trained on."""
import numpy as np
import torch
from common import FEATURES, QAS
from lab import scenes, vlm
from tiny import answer, load


def three_objects(n, seed):
    """Scenes of three objects, which lab.scenes does not make: a scene of two and a scene of
    one, merged when the third object is clear of the other two."""
    twos = scenes.make_scenes(4 * n, seed, objects=(2, 2)).objects
    ones = scenes.make_scenes(4 * n, seed + 1, objects=(1, 1)).objects
    out = []
    for two, (c,) in zip(twos, ones, strict=True):
        gaps = [np.hypot(*np.subtract(o.centre, c.centre)) - o.radius - c.radius for o in two]
        if min(gaps) > 1.5 and len(out) < n:
            out.append([*two, c])
    return out


if __name__ == "__main__":
    model, tok, _ = load("stage2")
    three = three_objects(200, 28_997)
    feats = vlm.encode(torch.stack([scenes.render(objs) for objs in three]))
    said = answer(model, tok, feats, ["how many objects are there?"] * len(three))
    counts = {w: said.count(w) for w in sorted(set(said))}
    print(f"{len(three)} scenes of three objects, 'how many objects are there?':", counts)
    qs, truth = [], []
    for objs in three:
        a, b = objs[0], objs[1]
        qs.append(f"where is the {a.colour} {a.shape} relative to the {b.colour} {b.shape}?")
        truth.append(scenes.relation(a, b))
    said = answer(model, tok, feats, qs)
    print(f"three objects, relation of two: {100 * np.mean(np.array(said) == truth):.1f}%"
          f" right (four answers: 25% by chance)")
    words = {"what colour is the": "which colour is the",
             "what shape is the": "which shape is the",
             "how many objects are there?": "count the objects."}
    for kind in ("colour", "shape", "count"):
        rows = [(i, q, a) for i, t in enumerate(QAS) for k, q, a in t if k == kind]
        for label, change in (("trained words", False), ("new words", True)):
            asked = [q for _, q, _ in rows]
            for old, new in words.items() if change else ():
                asked = [q.replace(old, new) for q in asked]
            said = answer(model, tok, FEATURES[[i for i, *_ in rows]], asked)
            right = np.mean([s == a for s, (_, _, a) in zip(said, rows, strict=True)])
            print(f"{kind:<6} {label:<14} {100 * right:5.1f}%   e.g. {asked[0]!r}")
