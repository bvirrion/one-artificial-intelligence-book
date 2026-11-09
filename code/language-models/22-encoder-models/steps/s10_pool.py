import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from retrieve import QUERIES, REPORT, answer_vectors, load, recall, vectors  # noqa: E402

model, tok = load("encoder")
queries = [QUERIES[i] for i in REPORT]
print(f"{len(REPORT):,} queries, {len(answer_vectors('encoder')):,} passages")
for pool in ("mean", "first"):
    asked = vectors(model, tok, queries, pool).numpy()
    at1, at10 = recall(answer_vectors("encoder", pool), asked)
    print(f"  {pool + ' of the features':22s} recall@1 {at1:.3f}   recall@10 {at10:.3f}")
