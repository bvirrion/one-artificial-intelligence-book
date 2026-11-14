"""Exercise 6: the clean-subset check of the GPT-3 report on our leak: the score on the
items the overlap search flags, on the others, and how many flagged items really leaked."""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bench import benchmark  # noqa: E402
from lab.harness import run  # noqa: E402
from lab.privacy import overlap_report  # noqa: E402
from leak import mix, tuned  # noqa: E402

bench = benchmark(seed=5)
tests = [f"{it.prompt} {it.target}" for it in bench.items]
for variant in ("clean", "leak"):
    model = tuned(variant)
    text = [re.sub(r"<\|\w+\|>", " ", model.tok.decode(ids))
            for ids, _ in mix(variant, model.tok)]
    dirty = np.zeros(400, bool)
    dirty[overlap_report(text, tests, n=8, k=3)["exact_items"]] = True
    passed = np.array(list(run(bench, model).per_item("passed").values()))
    print(f"{variant:<6} dirty {dirty.sum():>3} items ({dirty[:40].sum()} leaked)  "
          f"score dirty {passed[dirty].mean():.3f}  clean subset "
          f"{passed[~dirty].mean():.3f}  all {passed.mean():.3f}")
