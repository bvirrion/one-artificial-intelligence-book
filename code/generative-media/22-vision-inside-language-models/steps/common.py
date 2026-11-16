"""Chapter 22's shared measures: held-out scenes with their questions, the frozen features of
those scenes and of a blank image, and accuracy by kind of question."""
import numpy as np
from lab import scene_qa, scenes, vlm

TEST_SEED = 22_999
TEST, FEATURES, TURNS = vlm.make_data(400, TEST_SEED)
BLANK = vlm.encode(scenes.render([])[None]).expand(len(TEST.images), -1, -1)


def questions(kinds=scene_qa.KINDS):
    """(scene index, kind, question, answer) for every test question of the given kinds."""
    rng = np.random.default_rng(TEST_SEED)
    return [(i, k, q, a) for i, objs in enumerate(TEST.objects)
            for k, q, a in scene_qa.qa(objs, rng) if k in kinds]


def accuracy(model, tok, features=FEATURES, kinds=scene_qa.KINDS):
    """Exact-match accuracy in % by kind of question, and the mean over kinds."""
    qs = questions(kinds)
    replies = vlm.answer(model, tok, features[[i for i, *_ in qs]], [q for _, _, q, _ in qs])
    hits = {k: [] for k in kinds}
    for (_, k, _, a), r in zip(qs, replies, strict=True):
        hits[k].append(r.strip() == a)
    acc = {k: 100 * float(np.mean(v)) for k, v in hits.items()}
    return acc | {"mean": float(np.mean(list(acc.values())))}


def show(acc):
    print("  ".join(f"{k} {v:5.1f}" for k, v in acc.items()))

