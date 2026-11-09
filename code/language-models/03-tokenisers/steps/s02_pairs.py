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
