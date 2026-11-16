"""Search relevance on the generated shop (chapter 18)."""
import re
from collections import Counter

import numpy as np
from lab.rankmetrics import ndcg_at_k
from searchshop import KINDS, catalogue, judgements, queries
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

items = catalogue()  # lab.recsim's 2,000 items, each with a generated title and text
docs = [it.text for it in items]
test = queries(items, 1_000, seed=1)  # 250 queries of each kind
grade = judgements(items, test)  # 3: matches the query, 2: same type, 1: same category
kind = np.array([q.kind for q in test])


def terms(text):
    """Lower-case runs of letters and digits."""
    return re.findall(r"[a-z0-9]+", text.lower())


postings = {}  # term -> {document: how often the term occurs in it}
length = np.zeros(len(docs))
for d, text in enumerate(docs):
    words = terms(text)
    length[d] = len(words)
    for t, tf in Counter(words).items():
        postings.setdefault(t, {})[d] = tf
df = {t: len(p) for t, p in postings.items()}  # document frequency

N = len(docs)


def tfidf(query):
    """Sum over the query's terms of (1 + log tf) times log(N / df)."""
    s = np.zeros(N)
    for t in set(terms(query)):
        for d, tf in postings.get(t, {}).items():
            s[d] += (1 + np.log(tf)) * np.log(N / df[t])
    return s


def judge(scores, g=grade):
    """Mean reciprocal rank of the first item graded 3; nDCG at 10, gain 2^grade - 1."""
    ranked = np.take_along_axis(g, np.argsort(-scores, axis=1, kind="stable"), axis=1)
    rr = 1 / (1 + np.argmax(ranked == 3, axis=1))
    ndcg = ndcg_at_k(2.0 ** ranked - 1, 10, ideal=2.0 ** g - 1)
    return rr.mean(), ndcg.mean()


def table(models):
    """MRR by kind of query and in all, and nDCG at 10 in all, for each model."""
    print(f"{'MRR':22s}" + "".join(f"{k:>11s}" for k in (*KINDS, "all")) + "  nDCG@10")
    for name, s in models.items():
        mrr = [judge(s[kind == k], grade[kind == k])[0] for k in KINDS]
        m, n = judge(s)
        print(f"{name:22s}" + "".join(f"{v:11.3f}" for v in (*mrr, m)) + f" {n:8.3f}")


def bm25(query, k1=1.2, b=0.75):
    """Okapi BM25: idf times the term frequency saturated by k1 and normalised by the
    document's length with b."""
    s = np.zeros(N)
    for t in set(terms(query)):
        if t not in postings:
            continue
        idf = np.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        d = np.fromiter(postings[t], dtype=int)
        tf = np.fromiter(postings[t].values(), dtype=float)
        norm = k1 * (1 - b + b * length[d] / length.mean())
        s[d] += idf * tf * (k1 + 1) / (tf + norm)
    return s


scores = {"tf-idf": np.stack([tfidf(q.text) for q in test]),
          "BM25": np.stack([bm25(q.text) for q in test])}


vocab = [t for t in postings if t.isalpha()]  # model numbers are not corrected


def distance(a, b):
    """Levenshtein distance: the fewest insertions, deletions and substitutions."""
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def correct(query):
    """Each unknown word replaced by the most frequent known word within two edits."""
    out = []
    for w in terms(query):
        if w not in postings:
            near = [(distance(w, v), -df[v], v) for v in vocab
                    if abs(len(v) - len(w)) < 3]
            edits, _, best = min(near)
            w = best if edits <= 2 else w
        out.append(w)
    return " ".join(out)


fixed = [correct(q.text) for q in test]
scores["BM25, spelling fixed"] = np.stack([bm25(t) for t in fixed])

train = queries(items, 20_000, seed=7)  # generated training queries, never tested on
grams = HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4), n_features=2 ** 16)
classify = LogisticRegression(max_iter=1_000).fit(
    grams.transform([q.text for q in train]), [items[q.target].category for q in train])
proba = classify.predict_proba(grams.transform(fixed))  # (queries, categories)
category = np.array([it.category for it in items])
in_class = category[None, :] == classify.classes_[proba.argmax(1)][:, None]

right = classify.classes_[proba.argmax(1)] == [items[q.target].category for q in test]
print("category predicted right: " + ", ".join(
    f"{k} {right[kind == k].mean():.1%}" for k in KINDS))
lost = ((grade == 3) & ~in_class).any(1) & ~((grade == 3) & in_class).any(1)
print(f"queries whose every item graded 3 the filter removes: {lost.mean():.1%}")
base = scores["BM25, spelling fixed"]
column = {c: i for i, c in enumerate(classify.classes_)}
prior = np.log(proba[:, [column[c] for c in category]])  # log P(item's category)
scores["... category filter"] = np.where(in_class, base, -np.inf)
scores["... category boost"] = base + prior
table(scores)
