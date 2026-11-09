from collections import Counter

import numpy as np

# Generated: a small grammar of our own. Its scores describe this grammar, never English.
COMMON = {
    "DET": "the a this that every some no", "PRON": "she he they it we that you",
    "NOUN": "dog man book light watch run saw duck plan fire park ring house river city letter back cold square",
    "VERB": "sees takes finds likes reads book watch run saw duck plan light fire park ring opens lifts",
    "AUX": "can will must may", "ADJ": "old new light fast small red cold back square quiet",
    "ADV": "fast well back soon often in on over down up", "ADP": "in on with near by over down up",
    "SCONJ": "that if because", "CONJ": "and but or", "NUM": "two three four seven ten", "PUNCT": ". ! ?",
}
ENDINGS = {"NOUN": ["tion", "ness", "ment", "er", "ity", "al", "ens"], "VERB": ["izes", "ates", "ifies", "ens", "er"],
           "ADJ": ["ous", "ful", "ive", "al", "er", "ly"], "ADV": ["ly"]}  # planted: -al, -ens, -er, -ly are shared
RARE = {"NOUN": 8000, "VERB": 3000, "ADJ": 3000, "ADV": 400}  # invented words, most of them rare


def lexicon(seed=0):
    """Each tag's words, the common ones first, with Zipf-like weights 1 / rank."""
    rng = np.random.default_rng(seed)
    syllables = [c + v for c in "bdfgklmnprstvz" for v in "aeiou"]
    lex = {}
    for tag, words in COMMON.items():
        words = words.split()
        for _ in range(RARE.get(tag, 0)):
            stem = "".join(rng.choice(syllables, rng.integers(2, 4)))
            words.append(stem + rng.choice(ENDINGS[tag]))
        weights = 1 / np.arange(1, len(words) + 1)
        lex[tag] = (words, weights / weights.sum())
    return lex


def generate(n, seed=0, noise=0.03):
    """n tagged sentences from S -> clause (CONJ clause)* PUNCT, clause -> NP VP. Planted: a share noise of the
    tokens of words that can take several tags carry another of their tags, as when annotators disagree."""
    rng, lex = np.random.default_rng(seed), lexicon()
    tags_of = {}
    for tag, (words, _) in lex.items():
        for w in words:
            tags_of.setdefault(w, set()).add(tag)

    def word(tag):
        words, p = lex[tag]
        w = words[rng.choice(len(words), p=p)]
        if len(tags_of[w]) > 1 and rng.random() < noise:
            tag = rng.choice(sorted(tags_of[w] - {tag}))
        return (w, str(tag))

    def np_(depth):
        r = rng.random()
        if r < 0.25:
            return [word("PRON")]
        out = [word("DET")] if r < 0.85 else [word("NUM")]
        while rng.random() < 0.3:
            out.append(word("ADJ"))
        out += [word("NOUN")] + ([word("NOUN")] if rng.random() < 0.15 else [])  # compounds: "the fire plan"
        return out + ([word("ADP")] + np_(depth + 1) if depth < 2 and rng.random() < 0.2 else [])

    def vp(depth):
        out, r = [word("AUX")] if rng.random() < 0.2 else [], rng.random()
        out.append(word("VERB"))
        if r < 0.55:
            return out + np_(0)
        if r < 0.75:
            return out + [word("ADV")]
        if r < 0.9 or depth > 0:
            return out + np_(0) + [word("ADP")] + np_(1)
        return out + [word("SCONJ")] + np_(0) + vp(depth + 1)  # "she finds that the dog runs"

    def sentence():
        out = np_(0) + vp(0)
        while rng.random() < 0.2:
            out += [word("CONJ")] + np_(0) + vp(0)
        return out + [word("PUNCT")]

    return [sentence() for _ in range(n)]


if __name__ == "__main__":
    corpus = generate(6000)
    print(f"{len(corpus)} sentences, {sum(map(len, corpus))} tokens; the first two:")
    for s in corpus[:2]:
        print(" ".join(f"{w}/{t}" for w, t in s))
    tags = Counter(t for s in corpus for _, t in s)
    counts = [f"{t} {c}" for t, c in tags.most_common()]
    print("tags:", ", ".join(counts[:6]))
    print("     ", ", ".join(counts[6:]))
    vocab = {}
    for s in corpus:
        for w, t in s:
            vocab.setdefault(w, set()).add(t)
    print(f"{len(vocab)} word types; {sum(len(t) > 1 for t in vocab.values())} of them carry more than one tag")
