"""Exercise 7: incremental pair counts. The same merges as lab.tokenizer.train, with far less counting."""
import time
from collections import Counter, defaultdict
from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import PIECE, _merge, train


def fast_train(text, vocab_size):
    table = Counter(PIECE.findall(text))
    pieces = [list(p.encode("utf8")) for p in table]
    weights = list(table.values())
    counts, where = Counter(), defaultdict(set)
    for k, (ids, n) in enumerate(zip(pieces, weights, strict=True)):
        for pair in pairwise(ids):
            counts[pair] += n
            where[pair].add(k)
    merges = []
    for new in range(256, vocab_size):
        counts = +counts  # drops pairs whose count reached zero
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))
        merges.append(best)
        for k in where.pop(best):
            ids, n = pieces[k], weights[k]
            for pair in pairwise(ids):
                counts[pair] -= n
            pieces[k] = ids = _merge(ids, best, new)
            for pair in pairwise(ids):
                counts[pair] += n
                where[pair].add(k)
    return merges


text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")
for size in (512, 1024):
    start = time.perf_counter()
    slow = train(text, size)
    middle = time.perf_counter()
    fast = fast_train(text, size)
    end = time.perf_counter()
    print(f"{size}: same merges {slow == fast}; lab {middle - start:.1f} s, incremental {end - middle:.1f} s")
