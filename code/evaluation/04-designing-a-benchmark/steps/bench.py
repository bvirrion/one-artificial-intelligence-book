"""The benchmark recipe of ch. 4: eight kinds of task, three difficulty knobs, 400 items."""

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


def item(rng, kind, new_words, new_wording, long):
    words = word_lists()[1 if new_words else 0]
    top = 100 if long else 10  # two-digit numbers when long
    if kind in ("echo", "first_letter", "plural"):
        w = rng.choice(words)
        slots, answer = [w], {"echo": w, "first_letter": w[0], "plural": plural(w)}[kind]
    elif kind in ("last_word", "second_word"):
        ws = rng.sample(words, 4 if long else 3)
        slots, answer = [" ".join(ws)], ws[-1] if kind == "last_word" else ws[1]
    else:
        a, b = sorted(rng.sample(range(top), 2), reverse=True)
        slots = [a, b] if rng.random() < 0.5 or kind == "subtract" else [b, a]
        answer = {"add": a + b, "compare": a, "subtract": a - b}[kind]
    return WORDINGS[kind][new_wording].format(*slots), str(answer)


def benchmark(seed: int, n: int = 400, hard: float = 0.3, name: str = "bench",
              new_words: float | None = None) -> Suite:
    """n items, n/8 of each kind; each knob (new words, new wording, long) is on with
    probability `hard`, or the first with probability `new_words` if it is given."""
    rng, items = random.Random(seed), []
    for i in range(n):
        odds = [hard if new_words is None else new_words, hard, hard]
        kind, knobs = KINDS[i % 8], [rng.random() < p for p in odds]
        prompt, answer = item(rng, kind, *knobs)
        meta = {"kind": kind, "new_words": knobs[0], "new_wording": knobs[1],
                "long": knobs[2]}
        items.append(Item(f"{name}-{seed}-{i:03d}", prompt, answer, meta))
    return Suite(f"{name}-{seed}", tuple(items), exact())
