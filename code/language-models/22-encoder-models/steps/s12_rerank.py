import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import rerank  # noqa: E402
from lab.retrieval import recall_at_k  # noqa: E402

r = rerank()  # 800 steps of 2 groups of 8 pairs
print(f"training loss every 100 steps (a guess among 8: ln 8 = {math.log(8):.3f})")
print("  " + " ".join(f"{loss:.3f}" for _, loss in r["curve"]))
report, vector, reranked = (np.array(r[k]) for k in ("report", "vector", "reranked"))
print(f"{len(report):,} queries; the word vectors' top 20 for each, reread in pairs")
print(f"  word vectors           recall@1 {recall_at_k(vector[:, :1], report):.3f}"
      f"   in the top 20 {recall_at_k(vector, report):.3f}")
print(f"  reranked by the pair   recall@1 {recall_at_k(reranked[:, :1], report):.3f}")
ms = 1000 * r["score_seconds"] / len(report)
print(f"  {r['pairs']:,} pairs read, laptop {ms:.0f} ms a query")
