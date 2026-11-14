import numpy as np
from cross import load as load_cross
from lab.evalstats import paired_diff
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
seen = [j for j, t in enumerate(test) if not t][:len(unseen)]  # documents CROSS trained on
for label, js in (("test", unseen), ("trained-on", seen)):
    rr, docs = reciprocal(js), [qs[j].doc_id for j in js]  # clusters: one per document
    for name in ("CROSS", "fused"):
        lift = paired_diff(rr[name], rr["BM25"], clusters=docs)
        print(f"{len(js)} {label} questions, {name:5} - BM25 {lift.interval}, p {lift.p:.3f}")
