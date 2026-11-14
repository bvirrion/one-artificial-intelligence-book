"""Exercise 7: CROSS's own task, picking the paragraph that followed a sentence among four, on
documents it trained on and on documents it never read, with the three others from the same
document or from other documents."""
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from cross import load as load_cross  # noqa: E402
from cross import pairs  # noqa: E402
from lab.corpus import load_documents  # noqa: E402

score, _ = load_cross()
for split in ("train", "val"):
    data, rng = pairs(load_documents(split=split)), random.Random(7)
    picks = [rng.choice(data) for _ in range(200)]
    for kind in ("same document", "other documents"):
        right = []
        for question, answer, paras in picks:
            if kind == "same document":
                pool = [p for p in paras if not p.endswith(answer)]
            else:
                pool = [p for _, _, ps in rng.sample(data, 6) for p in ps if p not in paras]
            if len(pool) < 3:
                continue
            s = score(question, [answer, *rng.sample(pool, 3)])
            right.append(int(np.argmax(s) == 0))
        print(f"{split:5} documents, others from {kind:15}: right {np.mean(right):.3f} "
              f"of {len(right)} (chance 0.25)")
