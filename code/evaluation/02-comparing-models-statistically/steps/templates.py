"""144 wordings of the six task families, 24 each, and 50 tasks per wording:
7,200 tasks clustered by wording."""
import itertools
import random

from lab.harness import Item, Suite, exact
from lab.tasks import plural, word_lists

HEADS = {"echo": ["Repeat", "Echo", "Copy", "Say", "Write", "Type"],
         "first_letter": ["First letter", "Initial letter", "Opening letter",
                          "Starting letter"],
         "last_word": ["Last word", "Final word", "End word", "Closing word"],
         "plural": ["Plural of", "Plural form of", "The plural of", "Plural for"],
         "add": ["What is", "Compute", "Calculate", "Sum", "Add up", "Work out"],
         "compare": ["Larger", "Bigger", "Greater", "Max", "Higher", "Largest"]}
TAILS = {"echo": [": {}", " the word {}", " this word: {}", " {} please"],
         "first_letter": [" of {}", ": {}", " in {}", " of the word {}", " for {}",
                          " of {}?"],
         "last_word": [": {}", " of: {}", " in: {}", " of {}", " here: {}", "? {}"],
         "plural": [" {}", ": {}", " the word {}", " {}?", " {} please", " {} is"],
         "add": [" {}?", " {}", ": {}", " {} ="],
         "compare": [": {}", " of {}", " number: {}", " one: {}"]}


def slot(family, rng, words):
    """The slot's text and the right answer, as lab.tasks makes them."""
    if family == "last_word":
        a, b, c = rng.sample(words, 3)
        return f"{a} {b} {c}", c
    if family == "add":
        a, b = rng.randrange(10), rng.randrange(10)
        return f"{a}+{b}", str(a + b)
    if family == "compare":
        a, b = rng.sample(range(10), 2)
        return f"{a} or {b}", str(max(a, b))
    w = rng.choice(words)
    return w, {"echo": w, "first_letter": w[0], "plural": plural(w)}[family]


def template_suite(per=50, seed=4) -> Suite:
    rng, words, items = random.Random(seed), word_lists()[0], []
    for family in HEADS:
        for head, tail in itertools.product(HEADS[family], TAILS[family]):
            for k in range(per):
                text, answer = slot(family, rng, words)
                meta = {"family": family, "cluster": head + tail}
                prompt = (head + tail).format(text)
                items.append(Item(f"{head + tail}|{k}", prompt, answer, meta))
    return Suite("templates", tuple(items), exact())
