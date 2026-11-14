from collections import Counter

from lab.harness import run
from variants import FORMATS, PARSERS, SUITE, model

suite = SUITE.replace(format=FORMATS["system"])
b, a = model("B"), model("A")
print("model change, chat format:", run(SUITE, a).compare(run(SUITE, b)).line())
for p in ("exact", "normalised", "brackets"):
    s = suite.replace(grader=PARSERS[p])
    print(f"{p + ', system:':<19}", run(s, a).compare(run(s, b)).line())
for name, m in (("B", b), ("A", a)):
    before = run(suite.replace(grader=PARSERS["exact"]), m).per_item("passed")
    after = run(suite.replace(grader=PARSERS["normalised"]), m).per_item("passed")
    moves = Counter((before[k], after[k]) for k in before)
    print(f"{name}, exact -> normalised:  pass->pass {moves[1.0, 1.0]}  "
          f"fail->pass {moves[0.0, 1.0]}  pass->fail {moves[1.0, 0.0]}  "
          f"fail->fail {moves[0.0, 0.0]}")
