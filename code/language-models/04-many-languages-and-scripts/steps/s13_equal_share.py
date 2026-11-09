from collections import Counter, defaultdict
from itertools import pairwise

from lab.corpus import LANGUAGES, load_language
from lab.tokenizer import PIECE, Tokenizer, _merge

paragraphs = {lang: load_language(lang).split("\n\n") for lang in LANGUAGES}
fit = {lang: "\n\n".join(p[:425]) for lang, p in paragraphs.items()}
held = {lang: "\n\n".join(p[425:]) for lang, p in paragraphs.items()}


def train_weighted(weights, vocab_size=512):
    """Like lab.tokenizer.train, but each language's pieces count with an integer weight. Counts update in place."""
    table = Counter()
    for lang, w in weights.items():
        for piece, n in Counter(PIECE.findall(fit[lang])).items():
            table[piece] += n * w
    pieces, sizes = [list(p.encode("utf8")) for p in table], list(table.values())
    counts, where = Counter(), defaultdict(set)
    for k, ids in enumerate(pieces):
        for pair in pairwise(ids):
            counts[pair] += sizes[k]
            where[pair].add(k)
    merges = []
    for new in range(256, vocab_size):
        counts = +counts
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        for k in where.pop(best):
            for pair in pairwise(pieces[k]):
                counts[pair] -= sizes[k]
            pieces[k] = _merge(pieces[k], best, new)
            for pair in pairwise(pieces[k]):
                counts[pair] += sizes[k]
                where[pair].add(k)
    return merges


def report(name, weights):
    tok = Tokenizer(train_weighted(weights))
    count = {lang: len(tok.encode(text)) for lang, text in held.items()}
    row = " ".join(f"{lang} {count[lang] / count['en']:.2f}" for lang in LANGUAGES)
    print(f"{name:13} {row}  fairness {max(count.values()) / min(count.values()):.2f}  all {sum(count.values())}")


report("every byte", dict.fromkeys(LANGUAGES, 1))
report("equal bytes", {lang: round(1e8 / len(fit[lang].encode("utf8"))) for lang in LANGUAGES})
report("Hindi x 3", {lang: 3 if lang == "hi" else 1 for lang in LANGUAGES})
