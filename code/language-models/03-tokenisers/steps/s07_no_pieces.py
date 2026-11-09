from collections import Counter
from itertools import pairwise

from lab.data import DATA
from lab.tokenizer import _merge as merge

text = (DATA / "one_course_sample.txt").read_text(encoding="utf8")[:40_000]
ids = list(text.encode("utf8"))
vocab = {i: bytes([i]) for i in range(256)}
for new in range(256, 296):
    counts = Counter(pairwise(ids))
    pair = min(counts, key=lambda p: (-counts[p], p))
    ids = merge(ids, pair, new)
    vocab[new] = vocab[pair[0]] + vocab[pair[1]]
print([vocab[i].decode("utf8") for i in range(256, 268)])
print(f"{len(text)} characters, {len(ids)} tokens after 40 merges")
print("merges across words:", [vocab[i].decode("utf8") for i in range(256, 296) if b" " in vocab[i][1:]])
