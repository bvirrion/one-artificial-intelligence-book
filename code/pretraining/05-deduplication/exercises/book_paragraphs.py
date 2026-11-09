"""Exercise 8: duplicated paragraphs inside the books themselves, exact and near, at three thresholds."""
from collections import Counter

from lab.corpus import load_documents
from lab.dedup import jaccard, near_duplicates, shingles, stable_hash

paragraphs = [(domain, doc, p) for domain, doc, text in load_documents("base") for p in text.split("\n\n")
              if len(p.split()) >= 20]
keys = Counter(stable_hash(" ".join(p.lower().split()).encode("utf8")) for _, _, p in paragraphs)
print(f"{len(paragraphs):,} paragraphs of 20 words or more; {sum(keys.values()) - len(keys)} exact copies")
texts = [p for _, _, p in paragraphs]
for threshold in (0.8, 0.6, 0.4):
    clusters = near_duplicates(texts, threshold=threshold)
    pairs = [(c[0], i) for c in clusters for i in c[1:]]
    same_doc = sum(paragraphs[a][1] == paragraphs[b][1] for a, b in pairs)
    print(f"threshold {threshold}: {len(clusters)} clusters, {len(pairs)} paragraphs to drop, {same_doc} in the same"
          f" document as the one kept; subjects {dict(Counter(paragraphs[b][0] for _, b in pairs))}")
a, b = max(pairs, key=lambda ab: jaccard(shingles(texts[ab[0]]), shingles(texts[ab[1]])))
print(f"the closest pair at 0.4, Jaccard {jaccard(shingles(texts[a]), shingles(texts[b])):.3f}:")
print("  ", ascii(texts[a][:110]))
print("  ", ascii(texts[b][:110]))
