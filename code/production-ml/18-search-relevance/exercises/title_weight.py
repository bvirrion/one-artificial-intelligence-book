"""Fields: BM25 on the title alone, on title and description, and with the title's
terms counted three times, as a simple stand-in for BM25F's field weights."""
import numpy as np
import skit as K
from lab.rag import BM25Index

texts = {"title only": [it.title for it in K.items], "title and description": K.docs,
         "title counted three times": [f"{it.title} {it.title} {d}"
                                       for it, d in zip(K.items, K.docs, strict=True)]}
fixed = [K.correct(q.text) for q in K.test]
print("MRR                         " + "".join(f"{k:>11s}" for k in (*K.KINDS, "all")))
for name, t in texts.items():
    index = BM25Index().build(t)
    s = np.stack([index.scores(q) for q in fixed])
    mrr = [K.judge(s[K.kind == q], K.grade[K.kind == q])[0] for q in K.KINDS]
    print(f"{name:28s}" + "".join(f"{v:11.3f}" for v in (*mrr, K.judge(s)[0])))
