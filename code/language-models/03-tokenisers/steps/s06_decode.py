from collections import Counter
from itertools import pairwise

text = "The light of the star, the light of the sun."
ids = list(text.encode("utf8"))
print(len(text), "characters,", len(ids), "bytes")
print(ids[:12])
print(bytes(ids[:3]), "decodes to", repr(bytes(ids[:3]).decode("utf8")))
print("cafe with an accent:", list("caf\u00e9".encode("utf8")))

counts = Counter(pairwise(ids))
for (a, b), n in counts.most_common(5):
    print(f"{bytes([a, b])!r:9} ({a:3d}, {b:3d})  {n}")

def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


pair = max(counts, key=counts.get)
merged = merge(ids, pair, 256)
print(f"merge {bytes(pair)!r} into 256: {len(ids)} -> {len(merged)} tokens")
print(merged[:12])

merges = []
vocab = {i: bytes([i]) for i in range(256)}
current = ids
for new in range(256, 266):
    counts = Counter(pairwise(current))
    pair = min(counts, key=lambda p: (-counts[p], p))
    current = merge(current, pair, new)
    merges.append(pair)
    vocab[new] = vocab[pair[0]] + vocab[pair[1]]
    print(f"{new}: {vocab[pair[0]]!r} + {vocab[pair[1]]!r} ({counts[pair]} times), length now {len(current)}")

ranks = {pair: i for i, pair in enumerate(merges)}


def encode(text):
    ids = list(text.encode("utf8"))
    while len(ids) > 1:
        pair = min(pairwise(ids), key=lambda p: ranks.get(p, 1 << 60))
        if pair not in ranks:
            break
        ids = merge(ids, pair, 256 + ranks[pair])
    return ids


print(encode("The light of the moon"))
print([vocab[i] for i in encode("The light of the moon")])

def decode(ids):
    return b"".join(vocab[i] for i in ids).decode("utf8")


for s in ("The light of the moon", "caf\u00e9 at night", ""):
    assert decode(encode(s)) == s
    print(f"{ascii(s)}: {len(s)} characters, {len(encode(s))} tokens, round trip ok")
