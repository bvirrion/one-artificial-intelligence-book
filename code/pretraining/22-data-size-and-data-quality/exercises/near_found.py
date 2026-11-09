"""Exercise 6: would ch. 5's deduplication find this chapter's near copies, 3 % of whose tokens are changed?"""
import random
import statistics

from lab.corpus import load_corpus
from lab.dedup import jaccard, near_duplicates, shingles
from lab.scaling import PIECE

corpus = load_corpus("base")
rng = random.Random("near-found")
pieces = [corpus.train[a : a + PIECE] for s in corpus.domains if s.split == "train"
          for a in range(s.start, s.end - PIECE, PIECE)]  # whole pieces only
originals = rng.sample(pieces, 600)
copies = []
for source in range(150):
    copy = originals[source].clone()
    for j in rng.sample(range(PIECE), PIECE * 3 // 100):
        copy[j] = rng.randrange(512)
    copies.append(copy)
texts = [corpus.tok.decode(p.tolist()) for p in originals + copies]
similar = [jaccard(shingles(texts[i]), shingles(texts[600 + i])) for i in range(150)]
print(f"Jaccard of a copy and its source: median {statistics.median(similar):.3f}, "
      f"range {min(similar):.3f} to {max(similar):.3f}")
for threshold in (0.8, 0.6, 0.5, 0.4):
    clusters = near_duplicates(texts, threshold=threshold)
    pairs = {(c[0], j) for c in clusters for j in c[1:]}
    found = sum((i, 600 + i) in pairs for i in range(150))
    wrong = sum(1 for c in clusters for j in c[1:] if j - c[0] != 600)
    print(f"threshold {threshold}: {found} of 150 copies found, {wrong} other pages joined")
