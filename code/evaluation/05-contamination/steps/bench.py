"""The benchmark of ch. 5: chapter 4's recipe, its items shuffled so that their order
carries no information, with the two rewrites a contamination audit needs."""

import random

from lab.harness import Item, Suite, exact
from lab.tasks import plural, word_lists

KINDS = ["echo", "first_letter", "last_word", "plural", "add", "compare", "second_word",
         "subtract"]
WORDINGS = {  # the training wording, then a held-out one
    "echo": ("Repeat: {}", "Say {} again"),
    "first_letter": ("First letter of {}", "Which letter does {} start with?"),
    "last_word": ("Last word: {}", "Give the final word of: {}"),
    "plural": ("Plural of {}", "More than one {} is"),
    "add": ("What is {}+{}?", "Add {} and {}"),
    "compare": ("Larger: {} or {}", "Which is bigger, {} or {}?"),
    "second_word": ("Second word: {}", "Give the second word of: {}"),
    "subtract": ("What is {}-{}?", "Take {1} from {0}"),
}


def draw(rng, kind, new_words, long):
    """The slots of one item and its answer."""
    words = word_lists()[1 if new_words else 0]
    if kind in ("echo", "first_letter", "plural"):
        w = rng.choice(words)
        return [w], {"echo": w, "first_letter": w[0], "plural": plural(w)}[kind]
    if kind in ("last_word", "second_word"):
        ws = rng.sample(words, 4 if long else 3)
        return [" ".join(ws)], ws[-1] if kind == "last_word" else ws[1]
    a, b = sorted(rng.sample(range(100 if long else 10), 2), reverse=True)
    slots = [a, b] if rng.random() < 0.5 or kind == "subtract" else [b, a]
    return slots, str({"add": a + b, "compare": a, "subtract": a - b}[kind])


def make(id, kind, slots, answer, knobs, wording=0):
    meta = {"kind": kind, "slots": slots, **knobs}
    return Item(id, WORDINGS[kind][wording].format(*slots), answer, meta)


def benchmark(seed: int, n: int = 400, hard: float = 0.5, name: str = "bench") -> Suite:
    """n items, n/8 of each kind, new words and long slots each with probability `hard`;
    then shuffled, so that the file's order is one random order of its items."""
    rng, items = random.Random(seed), []
    for i in range(n):
        kind = KINDS[i % 8]
        knobs = {"new_words": rng.random() < hard, "long": rng.random() < hard}
        slots, answer = draw(rng, kind, **knobs)
        items.append(make(f"{name}-{seed}-{i:03d}", kind, slots, answer, knobs))
    rng.shuffle(items)
    return Suite(f"{name}-{seed}", tuple(items), exact())


def reworded(item: Item) -> Item:
    """The same item in its kind's held-out wording."""
    m = item.meta
    knobs = {"new_words": m["new_words"], "long": m["long"]}
    return make(item.id + "-r", m["kind"], m["slots"], item.target, knobs, wording=1)


def twin(item: Item, seed: int = 0) -> Item:
    """A perturbed twin: same kind, same knobs, same wording, new slots."""
    m = item.meta
    knobs = {"new_words": m["new_words"], "long": m["long"]}
    rng = random.Random(f"{item.id}-{seed}")
    slots, answer = draw(rng, m["kind"], **knobs)
    return make(item.id + f"-t{seed}", m["kind"], slots, answer, knobs)
