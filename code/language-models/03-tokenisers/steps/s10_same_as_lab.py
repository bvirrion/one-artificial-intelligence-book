from collections import Counter
from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import PIECE, _merge, train


def our_train(text, vocab_size):
    pieces = {tuple(p.encode("utf8")): n for p, n in Counter(PIECE.findall(text)).items()}
    merges = []
    for new in range(256, vocab_size):
        counts = Counter()
        for piece, n in pieces.items():
            for pair in pairwise(piece):
                counts[pair] += n
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        pieces = {tuple(_merge(list(piece), best, new)): n for piece, n in pieces.items()}
    return merges


text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:50_000]
ours, lab = our_train(text, 356), train(text, 356)
print(f"{len(ours)} merges, identical to the lab's: {ours == lab}")
