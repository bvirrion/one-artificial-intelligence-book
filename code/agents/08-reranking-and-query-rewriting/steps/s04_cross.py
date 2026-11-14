import numpy as np
from cross import load as load_cross
from lab.rag import first_hit, fuse
from setup import load

qs, chunks, bm25, first, test = load()
score, report = load_cross()  # trained once: a quarter of an hour on one core
print(f"CROSS: {report['pairs']:,} paragraphs, {report['steps']} steps, "
      f"{report['seconds']} s")
print("loss (a guess among 4: 1.39):", " ".join(f"{x:.2f}" for x in report["curve"][::4]))
DEPTH = 20  # CROSS rereads the first stage's top 20


def orders(j):
    """The top 20 as BM25 ranks them, as CROSS does, and the two lists fused."""
    ids = first[j][:DEPTH]
    s = np.array(score(qs[j].question, [chunks[i].text for i in ids]))
    cross = [ids[k] for k in np.argsort(-s, kind="stable")]
    return {"BM25": ids, "CROSS": cross, "fused": fuse([ids, cross])}


def reciprocal(js):
    """Each question's reciprocal rank of the answer, for each order."""
    out = {}
    for j in js:
        for name, order in orders(j).items():
            r = first_hit([chunks[i] for i in order], qs[j])
            out.setdefault(name, []).append(1 / r if r else 0.0)
    return {name: np.array(v) for name, v in out.items()}


unseen = [j for j, t in enumerate(test) if t]
for name, rr in reciprocal(unseen).items():
    print(f"{len(unseen)} test questions, {name:6} MRR {rr.mean():.3f}  recall at 1 "
          f"{np.mean(rr == 1):.3f}")
