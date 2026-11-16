"""Questions and answers about lab.scenes (Book 13 ch. 20; used by ch. 21, 22, 24, 25 and 28).

Two uses. A classifier reads one label per kind of question, LABELS, all from the scene record:
colour, shape, size and cell of a one-object scene's object, and for two objects the relation
of the canonical first to the second (canonical: the object whose colour, then shape, comes
first in COLOURS and SHAPES; a pair with the same colour and shape has no relation label).
A language model reads questions and answers in words, `qa(objects, rng)`, drawn from the same
record, so that every answer can be checked with no learned part.

labels(objects) -> {kind: index or -1}; answer_words(kind) -> tuple of answer words
qa(objects, rng, kinds=KINDS) -> [(kind, question, answer)]; ordered(objects) -> (a, b) or None
"""
import numpy as np

from lab.images import SHAPES
from lab.scenes import COLOURS, POSITIONS, RELATIONS, SIZES, cell, relation

LABELS = {"colour": tuple(COLOURS), "shape": SHAPES, "size": SIZES, "where": POSITIONS,
          "relation": RELATIONS}
KINDS = ("colour", "shape", "size", "where", "relation", "exists", "count")


def answer_words(kind):
    """The possible answers of a kind of question, as words."""
    return {"exists": ("yes", "no"), "count": ("one", "two")}.get(kind) or LABELS[kind]


def ordered(objects):
    """The two objects in canonical order, or None if the order is not defined."""
    if len(objects) != 2:
        return None
    key = [(tuple(COLOURS).index(o.colour), SHAPES.index(o.shape)) for o in objects]
    if key[0] == key[1]:
        return None
    return tuple(objects) if key[0] < key[1] else tuple(objects[::-1])


def labels(objects, size=32):
    """One label index per kind of LABELS, -1 where the scene does not answer it."""
    out = dict.fromkeys(LABELS, -1)
    if len(objects) == 1:
        (o,) = objects
        out["colour"] = tuple(COLOURS).index(o.colour)
        out["shape"] = SHAPES.index(o.shape)
        out["size"] = SIZES.index(o.size)
        out["where"] = POSITIONS.index(cell(o.centre, size))
    pair = ordered(objects)
    if pair is not None:
        out["relation"] = RELATIONS.index(relation(*pair))
    return out


def _noun(o):
    return f"the {o.colour} {o.shape}"


def qa(objects, rng, kinds=KINDS, size=32):
    """Questions with their true answers, one per kind the scene can answer, in words."""
    out = []
    one = objects[0] if len(objects) == 1 else None
    if one is not None:
        if "colour" in kinds:
            out.append(("colour", f"what colour is the {one.shape}?", one.colour))
        if "shape" in kinds:
            out.append(("shape", f"what shape is the {one.colour} object?", one.shape))
        if "size" in kinds:
            out.append(("size", f"is {_noun(one)} small or large?", one.size))
        if "where" in kinds:
            out.append(("where", f"where is {_noun(one)}?", cell(one.centre, size)))
    pair = ordered(objects)
    if pair is not None and "relation" in kinds:
        a, b = pair
        question = f"where is {_noun(a)} relative to {_noun(b)}?"
        out.append(("relation", question, relation(a, b)))
    if "exists" in kinds:
        colour = tuple(COLOURS)[rng.integers(len(COLOURS))]
        shape = SHAPES[rng.integers(len(SHAPES))]
        present = any(o.colour == colour and o.shape == shape for o in objects)
        out.append(("exists", f"is there a {colour} {shape}?", "yes" if present else "no"))
    if "count" in kinds:
        out.append(("count", "how many objects are there?", ("one", "two")[len(objects) - 1]))
    return out


def label_table(objects_list, size=32):
    """(n, len(LABELS)) int64 array of labels, columns in LABELS order."""
    rows = [[labels(o, size)[k] for k in LABELS] for o in objects_list]
    return np.array(rows, dtype=np.int64)
