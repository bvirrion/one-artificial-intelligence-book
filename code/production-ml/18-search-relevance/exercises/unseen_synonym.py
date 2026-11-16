"""Paraphrase queries with synonyms the dense model never saw in training."""
import numpy as np
import skit as K
from searchshop import FEATURES

NEW = {"headphones": "headset", "charger": "wall plug", "keyboard": "keys", "cable": "wire",
       "lamp": "lightbulb", "backpack": "daypack", "bottle": "canteen", "puzzle": "riddle",
       "mat": "pad", "kettle": "teapot", "knife": "cutter", "tent": "bivouac",
       "guitar": "ukulele", "racket": "bat", "rug": "runner", "kite": "glider"}
qs, rows = [], []
for r, q in enumerate(K.test):
    if q.kind == "paraphrase" and q.fields["type"] in NEW:
        extra = q.fields.get("feature", q.fields.get("colour"))
        word = FEATURES.get(extra, extra) if "feature" in q.fields else extra
        qs.append(f"{word} {NEW[q.fields['type']]}")
        rows.append(r)
g = K.grade[rows]
old = [K.test[r].text for r in rows]
print(f"{len(rows)} paraphrase queries whose type has a new synonym, e.g. {qs[0]!r}")
print("MRR                 synonyms seen in training   new synonyms")
for name, f in (("BM25, fixed", lambda t: np.stack([K.bm25(K.correct(x)) for x in t])),
                ("dense", K.dense)):
    print(f"{name:20s} {K.judge(f(old), g)[0]:20.3f} {K.judge(f(qs), g)[0]:14.3f}")
