"""Exercise 7: lab.harness at temperature 0.7, B run in batches of 64 and then of 1 under
the same name, with the cache and without it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Decoding, LabModel, run  # noqa: E402
from variants import SUITE, model  # noqa: E402

hot = SUITE.replace(decoding=Decoding(temperature=0.7))
b64 = model("B")
b1 = LabModel(b64.model, b64.tok, "B", batch=1)
print("same model id:", b64.id == b1.id)
first = run(hot, b64)
for cache in (True, False):
    other = run(hot, b1, cache=cache)
    same = sum(x["reply"] == y["reply"] for x, y in zip(first.records, other.records,
                                                         strict=True))
    print(f"batch 1, cache={cache!s:<5}  score {other.score()['all'].estimate:.3f}  "
          f"replies equal to batch 64's: {same} of 600")
print("batch 64            score", f"{first.score()['all'].estimate:.3f}")
