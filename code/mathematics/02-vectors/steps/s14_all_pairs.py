import re
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
text = (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8")
words = re.findall(r"[a-z]+", text.lower())
print(len(words), "words,", len(set(words)), "different")

counts = Counter(words)
vocab = [w for w, _ in counts.most_common(2000)]
index = {w: i for i, w in enumerate(vocab)}
contexts = vocab[50:550]
column = {w: i for i, w in enumerate(contexts)}
print("commonest:", vocab[:6], "first contexts:", contexts[:4])

table = np.zeros((2000, 500))
for t, w in enumerate(words):
    if w in index:
        for c in words[max(0, t - 2) : t] + words[t + 1 : t + 3]:
            if c in column:
                table[index[w], column[c]] += 1
print("table:", table.shape, "total count", int(table.sum()))
for w in ("acid", "the"):
    row = table[index[w]]
    top = np.argsort(-row)[:5]
    print(w, [(contexts[i], int(row[i])) for i in top])


def nearest(query, scores, n=5):
    order = np.argsort(-scores)
    return [vocab[i] for i in order if vocab[i] != query][:n]


for q in ("acid", "cell", "energy", "water", "star"):
    print(q, "->", nearest(q, table @ table[index[q]]))

norms = np.linalg.norm(table, axis=1)
print("word       count   norm")
for w in ("the", "of", "a", "is", "acid", "cell", "energy", "codons"):
    print(f"{w:8s} {counts[w]:6d} {norms[index[w]]:7.1f}")
freq = np.array([counts[w] for w in vocab])
print("correlation of log count and log norm:",
      np.corrcoef(np.log(freq[norms > 0]), np.log(norms[norms > 0]))[0, 1])
print("words with the largest norms:", [vocab[i] for i in np.argsort(-norms)[:5]])


def cosines(query):
    q = table[index[query]]
    if not q.any():
        return None
    safe = np.where(norms > 0, norms, np.inf)
    return table @ q / (safe * np.linalg.norm(q))


for q in ("acid", "cell", "energy", "star", "water", "the"):
    print(q, "->", nearest(q, cosines(q)))
print("develops ->", cosines("develops"))

c = cosines("acid")
for w in ("acids", "the"):
    print(f"acid and {w}: cos {c[index[w]]:.3f}, norms {norms[index['acid']]:.1f}",
          f"and {norms[index[w]]:.1f}, dot {table[index['acid']] @ table[index[w]]:.0f}")
print("nan left:", np.isnan(c).sum())

keep = norms > 0
unit = table[keep] / norms[keep][:, None]
kept = [w for w, k in zip(vocab, keep, strict=True) if k]
i = kept.index("acid")
cos = unit @ unit[i]
dist2 = ((unit - unit[i]) ** 2).sum(axis=1)
print("largest gap between dist2 and 2 - 2 cos:", np.abs(dist2 - (2 - 2 * cos)).max())
print("by cosine:", [kept[j] for j in np.argsort(-cos)[1:6]])
print("by dist2: ", [kept[j] for j in np.argsort(dist2)[1:6]])

all_cos = unit @ unit.T
print("all pairs:", all_cos.shape, "symmetric:", np.allclose(all_cos, all_cos.T))
slow = np.zeros((40, 40))
for a in range(40):
    for b in range(40):
        slow[a, b] = unit[a] @ unit[b]
print("largest gap to a double loop over 40 words:", np.abs(slow - all_cos[:40, :40]).max())
off = all_cos[np.triu_indices(len(kept), k=1)]
print("mean cosine over all pairs:", off.mean())
