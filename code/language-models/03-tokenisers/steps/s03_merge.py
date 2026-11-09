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
