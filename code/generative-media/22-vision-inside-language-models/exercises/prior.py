"""Exercise 4: the language prior in the data. For each kind of question, the share of the
commonest answer in 20,000 training scenes' questions: what a model that never looks can get."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab import scene_qa, scenes, vlm  # noqa: E402

if __name__ == "__main__":
    data = scenes.make_scenes(20_000, vlm.TRAIN_SEED)
    rng = np.random.default_rng(vlm.TRAIN_SEED)
    answers = {k: Counter() for k in scene_qa.KINDS}
    for objs in data.objects:
        for k, _, a in scene_qa.qa(objs, rng):
            answers[k][a] += 1
    for k, c in answers.items():
        top, n = c.most_common(1)[0]
        print(f"{k:<9} {len(c):2d} answers, commonest '{top}' {100 * n / c.total():5.1f}%")
