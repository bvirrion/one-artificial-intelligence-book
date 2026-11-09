from collections import Counter

from lab.toylang import ADJECTIVES, NOUNS, TARGET_WORDS, VERBS, decode
from s02_split import HELD_OUT, splits
from s03_gru import GRUTranslator, greedy, tensors
from s04_transformer import Transformer
from s05_attention import load

HELD = {NOUNS[noun] for noun, _ in HELD_OUT}  # kitsu and hime


def rule(word):
    """What a target word is, by the rule of the grammar that put it there."""
    if word in HELD:
        return "held-out noun"
    if word in NOUNS.values():
        return "other noun"
    if word in ADJECTIVES.values():
        return "adjective"
    if word.rstrip("n") in VERBS.values():
        return "verb"
    return {"ka": "plural ka", "o": "object o", "dene": "dene"}.get(word, "end of sentence")


_, _, compositional = splits()
for name, model in (("GRU", load(GRUTranslator(), "s03_gru")),
                    ("transformer", load(Transformer(), "s04_transformer"))):
    source, _ = tensors(compositional)
    first, swaps = Counter(), Counter()
    for ids, (_, target) in zip(greedy(model, source).tolist(), compositional, strict=True):
        out, want = [*decode(ids, TARGET_WORDS), "</s>"], [*target, "</s>"]
        if out != want:
            k = next(i for i, (a, b) in enumerate(zip(out, want, strict=False)) if a != b)
            first[rule(want[k])] += 1
            swaps[want[k], out[k]] += 1
    print(f"{name}: {sum(first.values())} wrong sentences; the first wrong word is")
    print("  " + ", ".join(f"{r} {n}" for r, n in first.most_common()))
    common = swaps.most_common(3)
    print("  most common: " + ", ".join(f"{a} -> {b} ({n})" for (a, b), n in common))
