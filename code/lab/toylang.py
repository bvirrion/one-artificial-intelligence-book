"""A generated toy language pair, as Book 3 chapter 20 teaches it; chapter 22 uses it too.

The source is English-like: "some old dogs see a cat". The target is an invented language
whose grammar differs in five ways a translator must learn:

    order       subject, object, verb (SOV) instead of subject, verb, object
    adjective   after its noun instead of before
    number      no articles; a plural marker "ka" after a plural noun phrase, and the verb
                agrees with the subject's number ("miru" for one, "mirun" for several)
    object      the object's noun phrase ends with the case marker "o"
    clauses     "A because B" becomes "B dene A": the reason comes first

Every target word is aligned to the source word it comes from ("ka" to "some", "o" to the
object's noun), so attention can be checked against the truth. Sentences are generated.
"""
import random

NOUNS = {"cat": "neko", "dog": "inu", "bird": "tori", "child": "ko", "farmer": "nofu",
         "teacher": "sensa", "horse": "uma", "fox": "kitsu", "king": "ou", "queen": "hime"}
PLURAL = {noun: {"child": "children", "fox": "foxes"}.get(noun, noun + "s") for noun in NOUNS}
SINGULAR = {**{p: n for n, p in PLURAL.items()}, **{n: n for n in NOUNS}}
ADJECTIVES = {"big": "oki", "small": "chiri", "red": "aka", "old": "furu", "young": "waka",
              "quick": "haya"}
VERBS = {"see": "miru", "chase": "oru", "help": "tasu", "follow": "tsuku", "like": "suku",
         "call": "yobu", "feed": "kuwa"}
SINGULAR_VERB = {lemma: lemma + "s" for lemma in VERBS}  # "a dog sees", "some dogs see"
LEMMA = {**{v: k for k, v in SINGULAR_VERB.items()}, **{k: k for k in VERBS}}

SPECIALS = ["<pad>", "<s>", "</s>"]
PAD, START, END = 0, 1, 2
SOURCE_WORDS = SPECIALS + ["a", "some", "because", *NOUNS, *PLURAL.values(), *ADJECTIVES,
                           *VERBS, *SINGULAR_VERB.values()]
TARGET_WORDS = SPECIALS + ["ka", "o", "dene", *NOUNS.values(), *ADJECTIVES.values(),
                           *VERBS.values(), *(word + "n" for word in VERBS.values())]
SOURCE_VOCAB = {word: i for i, word in enumerate(SOURCE_WORDS)}
TARGET_VOCAB = {word: i for i, word in enumerate(TARGET_WORDS)}


def _noun_phrase(rng):
    """(words, number, noun): an article, perhaps an adjective, and a noun."""
    plural = rng.random() < 0.5
    words = ["some" if plural else "a"]
    if rng.random() < 0.5:
        words.append(rng.choice(list(ADJECTIVES)))
    noun = rng.choice(list(NOUNS))
    return [*words, PLURAL[noun] if plural else noun], plural, noun


def _clause(rng, held_out):
    """One clause, subject verb object, avoiding any (noun, role) pair in held_out."""
    while True:
        subject, plural, s_noun = _noun_phrase(rng)
        obj, _, o_noun = _noun_phrase(rng)
        if (s_noun, "subject") not in held_out and (o_noun, "object") not in held_out:
            break
    lemma = rng.choice(list(VERBS))
    return [*subject, lemma if plural else SINGULAR_VERB[lemma], *obj]


def _translate_clause(words, offset):
    """Target words and, for each, the index of the source word it comes from."""
    verb_at = next(i for i, w in enumerate(words) if w in LEMMA)
    lemma = LEMMA[words[verb_at]]

    def phrase(start, end, is_object):
        part = words[start:end]
        noun_at = start + len(part) - 1
        out, align = [NOUNS[SINGULAR[part[-1]]]], [noun_at]
        if len(part) == 3:
            out.append(ADJECTIVES[part[1]])
            align.append(start + 1)
        if part[0] == "some":
            out.append("ka")
            align.append(start)
        if is_object:
            out.append("o")
            align.append(noun_at)
        return out, align

    s_words, s_align = phrase(0, verb_at, False)
    o_words, o_align = phrase(verb_at + 1, len(words), True)
    plural = words[0] == "some"
    verb = VERBS[lemma] + ("n" if plural else "")
    target = s_words + o_words + [verb]
    alignment = [offset + i for i in s_align + o_align + [verb_at]]
    return target, alignment


def translate(source):
    """The target sentence for a list of source words, and its alignment to the source."""
    if "because" in source:
        cut = source.index("because")
        first, first_align = _translate_clause(source[:cut], 0)
        reason, reason_align = _translate_clause(source[cut + 1:], cut + 1)
        return reason + ["dene"] + first, reason_align + [cut] + first_align
    return _translate_clause(source, 0)


def make_pairs(n, seed, max_words=8, held_out=None, two_clauses=0.3):
    """n distinct (source, target) pairs of word lists, at most max_words source words each.

    held_out: (noun, role) pairs, role "subject" or "object", kept out of every sentence.
    two_clauses: the probability of trying "A because B" (kept only if it fits in max_words).
    """
    rng = random.Random(seed)
    held_out = set(held_out or ())
    pairs, seen = [], set()
    while len(pairs) < n:
        source = _clause(rng, held_out)
        if rng.random() < two_clauses:
            source = [*source, "because", *_clause(rng, held_out)]
        if len(source) > max_words or tuple(source) in seen:
            continue
        seen.add(tuple(source))
        pairs.append((source, translate(source)[0]))
    return pairs


def roles(source):
    """The (noun, role) pairs a source sentence contains, for building held-out splits."""
    found = []
    for clause in " ".join(source).split(" because "):
        words = clause.split()
        verb_at = next(i for i, w in enumerate(words) if w in LEMMA)
        found += [(SINGULAR[words[verb_at - 1]], "subject"), (SINGULAR[words[-1]], "object")]
    return found


def encode(words, vocab, length=None):
    """Ids of the words between <s> and </s>, padded with <pad> to length if given."""
    ids = [START, *(vocab[w] for w in words), END]
    if length is not None:
        if len(ids) > length:
            raise ValueError(f"{len(ids)} ids do not fit in {length}")
        ids += [PAD] * (length - len(ids))
    return ids


def decode(ids, words):
    """Words for ids, stopping at </s> and skipping <s> and <pad>."""
    out = []
    for i in ids:
        if i == END:
            break
        if i not in (START, PAD):
            out.append(words[i])
    return out
