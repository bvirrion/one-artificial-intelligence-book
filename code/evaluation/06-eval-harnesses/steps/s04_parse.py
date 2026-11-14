import re

from lab.harness import run
from variants import FORMATS, PARSERS, SUITE, VARIANTS, model

suite = SUITE.replace(format=FORMATS["system"])  # 'You are a helpful assistant.' first
for name in ("B", "A"):
    replies = [r["reply"] for r in run(suite, model(name)).records]
    bracketed = sum(re.search(r"\[(.*?)\]", x) is not None for x in replies)
    print(f"{name}: {bracketed} of 600 replies in brackets, e.g.", replies[:6])
print(" " * 8 + "".join(f"{p:>12}" for p in PARSERS))
for name in VARIANTS:
    m = model(name)
    scores = [run(suite.replace(grader=g), m).score()["all"].estimate
              for g in PARSERS.values()]
    print(f"{name:<8}" + "".join(f"{s:>12.3f}" for s in scores))
