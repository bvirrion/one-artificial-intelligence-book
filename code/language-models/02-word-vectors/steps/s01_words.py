import re
from collections import Counter

from lab.corpus import load_text

words = re.findall(r"[a-z]+", load_text("base").lower())
counts = Counter(words)
vocab = [w for w, _ in counts.most_common(10_000)]
kept = sum(counts[w] for w in vocab)
print(f"{len(words)} words, {len(counts)} different ones")
print(f"the 10000 commonest cover {kept / len(words):.4f} of the text")
print(vocab[:12])
print(vocab[3000:3012])
print(f"least common kept: {vocab[-1]!r}, {counts[vocab[-1]]} times")
