"""Chapter 28's held-out measures: 400 test scenes with no held-out pair and 400 made only of
held-out pairs, a blank image, accuracy by kind of question, and the acceptance bar."""
import numpy as np
from lab import scene_qa, scenes, vlm
from tiny import answer, data

TEST, FEATURES, QAS = data(400, 28_999)
NEW, NEW_FEATURES, NEW_QAS = data(400, 28_998, held_out=True)
BLANK = vlm.encode(scenes.render([])[None]).expand(400, -1, -1)
KINDS = scene_qa.KINDS


def accuracy(model, tok, features=FEATURES, qas=QAS):
    """Exact-match accuracy in % by kind of question, and the mean over the kinds."""
    qs = [(i, k, q, a) for i, t in enumerate(qas) for k, q, a in t]
    replies = answer(model, tok, features[[i for i, *_ in qs]], [q for _, _, q, _ in qs])
    hits = {k: [] for k in KINDS}
    for (_, k, _, a), r in zip(qs, replies, strict=True):
        hits[k].append(r.strip() == a)
    acc = {k: 100 * float(np.mean(v)) for k, v in hits.items()}
    return acc | {"mean": float(np.mean(list(acc.values())))}


def show(label, acc):
    items = [f"{k} {v:5.1f}" for k, v in acc.items()]
    for i in range(0, len(items), 4):
        print(f"{label if i == 0 else '':<14}" + "  ".join(items[i : i + 4]))
