"""Weekend problem of chapter 7: an index for one small schema, from the tokeniser's 528 pieces to its size and its
per-step cost, then what a larger vocabulary would do. The larger vocabularies are made up: the 512 pieces and then
random joins of two pieces, a crude stand-in for more merges. The times are this machine's; the counts are not."""
import time
from types import SimpleNamespace

import numpy as np
import torch
from lab.base_model import base_model
from lab.grammar import TokenIndex, json_schema_to_regex, regex_to_dfa

torch.set_num_threads(1)
_, tok = base_model()
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"},
                                           "score": {"type": "integer", "minimum": 0, "maximum": 10},
                                           "tags": {"type": "array", "items": {"enum": ["red", "green", "blue"]},
                                                    "maxItems": 3}}}


def best_ms(f, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        times.append(time.perf_counter() - start)
    return 1000 * min(times)


regex = json_schema_to_regex(SCHEMA)
dfa = regex_to_dfa(regex)
index = TokenIndex(dfa, tok)
allowed = (index.next >= 0).sum(axis=1)
print("1. pattern:", regex)
print(f"2. {len(dfa.trans)} states, {int(allowed.sum()):,} allowed (state, token) entries of "
      f"{len(dfa.trans) * tok.vocab_size:,}; per state from {allowed.min()} to {allowed.max()}, median "
      f"{int(np.median(allowed))}")
print(f"3. at least {index.left[index.start]} tokens; the table takes {index.next.nbytes:,} bytes as int64")
look = best_ms(lambda: [index.allowed(s, 30) for s in range(len(dfa.trans))], 50) / len(dfa.trans)
print(f"4. build {best_ms(lambda: TokenIndex(dfa, tok), 5):.1f} ms; one mask from the index {1000 * look:.1f} us")
rng = np.random.default_rng(7)
pieces = [tok.vocab[t] for t in range(512)]
print("5. vocabulary  states  allowed entries  share   table MB (int32)  build ms  mask us")
for size in (528, 2048, 8192, 32768):
    vocab = list(pieces)
    while len(vocab) < size - 16:
        a, b = rng.integers(len(vocab), size=2)
        if len(vocab[a]) + len(vocab[b]) <= 16:
            vocab.append(vocab[a] + vocab[b])
    big = SimpleNamespace(vocab=vocab + [b"<special>"] * 16, vocab_size=size)
    build = best_ms(lambda big=big, size=size: TokenIndex(dfa, big, banned=range(size - 16, size)), 2)
    idx = TokenIndex(dfa, big, banned=range(size - 16, size))
    mask = best_ms(lambda idx=idx: [idx.allowed(s, 30) for s in range(len(dfa.trans))], 20) / len(dfa.trans)
    entries = int((idx.next >= 0).sum())
    print(f"   {size:10,}  {len(dfa.trans):6}  {entries:15,}  {entries / idx.next.size:.3f}  "
          f"{idx.next.size * 4 / 1e6:16.2f}  {build:8.1f}  {1000 * mask:7.1f}")
