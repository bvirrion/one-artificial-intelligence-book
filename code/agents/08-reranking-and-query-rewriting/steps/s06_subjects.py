import numpy as np
from cross import load as load_cross
from lab.evalstats import holm, paired_diff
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
docs = [qs[j].doc_id for j in unseen]  # clusters: one per document
rr, ps = reciprocal(unseen), []
for subject in sorted({d.split("/")[0] for d in docs}):
    js = [k for k, d in enumerate(docs) if d.startswith(subject + "/")]
    lift = paired_diff(rr["fused"][js], rr["BM25"][js], clusters=[docs[k] for k in js])
    ps.append(lift.p)
    print(f"{subject:9} {len(js):2} questions, fused - BM25 {lift.interval}, "
          f"p {lift.p:.3f}")
print("which survive Holm's correction for six looks:", holm(ps))
