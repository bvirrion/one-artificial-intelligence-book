"""Reciprocal rank fusion with four values of its constant k."""
import skit as K

print("k       " + "".join(f"{k:>11s}" for k in (*K.KINDS, "all")))
for k in (1, 10, 60, 200):
    s = K.rrf(K.lex, K.den, k=k)
    mrr = [K.judge(s[K.kind == q], K.grade[K.kind == q])[0] for q in K.KINDS]
    print(f"{k:<8d}" + "".join(f"{v:11.3f}" for v in (*mrr, K.judge(s)[0])))
