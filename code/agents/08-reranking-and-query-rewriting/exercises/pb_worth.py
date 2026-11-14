"""Weekend problem: is a second stage worth its milliseconds? Part I, the ceiling and the cost of
CROSS at each depth; Part II, the price of a point of MRR; Part III, how many test questions the
held-out documents could give, and what they could detect; Part IV, the decision rule applied to
CROSS, the linear reranker and the feedback rewrite."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cross import load as load_cross  # noqa: E402
from lab.corpus import load_documents  # noqa: E402
from lab.evalstats import mde, paired_diff  # noqa: E402
from lab.rag import SENTENCE, first_hit, fuse  # noqa: E402
from rewrite import feedback  # noqa: E402
from setup import load  # noqa: E402

qs, chunks, bm25, first, test = load()
score, _ = load_cross()
unseen = [j for j, t in enumerate(test) if t]
found = np.array([first_hit([chunks[i] for i in first[j]], qs[j]) for j in unseen])
print("Part I")
for depth in (5, 10, 20, 50):
    start = time.perf_counter()
    for j in unseen[:50]:
        score(qs[j].question, [chunks[i].text for i in first[j][:depth]])
    ms = 1000 * (time.perf_counter() - start) / 50
    print(f"depth {depth:2}: answers inside {np.mean((found > 0) & (found <= depth)):.3f}, "
          f"CROSS {ms:6.1f} ms a query")
print("Part II")
LIFT, LOW, HIGH, CROSS_MS = 0.004, -0.041, 0.048, 154.2  # s05 and s10
for name, lift in (("estimate", LIFT), ("upper end", HIGH)):
    print(f"{name:9}: {100 * lift:+.1f} points, {CROSS_MS / (100 * lift):7.1f} ms a point")
print("Part III")
n = sum(1 for _, _, text in load_documents(split="val") for p in text.split("\n\n")
        if 300 < len(p) < 1500 and len(parts := SENTENCE.split(p)) >= 3
        and 40 < len(parts[0]) < 250 and 60 < len(parts[1]) < 300)
SD = 0.313  # exercise 5: one question's difference, clusters included
print(f"questions the held-out documents can give: {n}; smallest lift they detect "
      f"{mde(SD, n):.3f}; 190 detect {mde(SD, 190):.3f}")
print("Part IV")
asked = [[i for i, _ in bm25.search(q.question, 100)] for q in qs]
fed = [fuse([a, [i for i, _ in bm25.search(feedback(q.question, bm25, chunks), 100)]])
       for a, q in zip(asked, qs, strict=True)]
hit5 = {k: np.array([0 < first_hit([chunks[i] for i in r[:5]], q) for r, q in
                     zip(v, qs, strict=True)], dtype=float) for k, v in (("a", asked), ("f", fed))}
lift5 = paired_diff(hit5["f"], hit5["a"], clusters=[q.doc_id for q in qs])
print(f"feedback fused, recall at 5 minus as asked, 2000 questions: {lift5.interval}, "
      f"p {lift5.p:.3f}")
