"""Exercise 5: a cache keyed on the request alone, at temperature 0.7, against one keyed on
the item too."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.harness import Decoding  # noqa: E402
from variants import SUITE, model  # noqa: E402

hot = SUITE.replace(decoding=Decoding(temperature=0.7))
counts = Counter(json.dumps(r) for r in hot.requests())
print("items whose request another item shares:", sum(n for n in counts.values() if n > 1),
      "in", sum(n > 1 for n in counts.values()), "distinct requests")
replies = [r.text for r in model("B").respond(hot.requests(), hot.decoding, seed=0)]
by_request = {json.dumps(r): x for r, x in zip(hot.requests(), replies, strict=True)}
served = [by_request[json.dumps(r)] for r in hot.requests()]
for name, got in (("keyed on item", replies), ("keyed on request", served)):
    score = sum(hot.grader.grade(it, x).passed for it, x in zip(hot.items, got, strict=True))
    print(f"{name:<17} score {score / 600:.3f}")
print("items served another item's reply:", sum(x != y for x, y in zip(replies, served,
                                                                      strict=True)))
