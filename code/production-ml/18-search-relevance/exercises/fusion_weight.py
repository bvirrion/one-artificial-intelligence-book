"""Score fusion's weight on BM25, from 0 (dense alone) to 1 (BM25 alone), by kind."""
import skit as K

print("w on BM25" + "".join(f"{k:>11s}" for k in (*K.KINDS, "all")))
for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0):
    s = w * K.minmax(K.lex) + (1 - w) * K.minmax(K.den)
    mrr = [K.judge(s[K.kind == q], K.grade[K.kind == q])[0] for q in K.KINDS]
    print(f"{w:9.1f}" + "".join(f"{v:11.3f}" for v in (*mrr, K.judge(s)[0])))
