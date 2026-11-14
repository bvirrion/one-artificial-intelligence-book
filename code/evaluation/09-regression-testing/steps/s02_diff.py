from collections import Counter

from gate import golden, model, released
from lab import harness as h

suite = golden()
old, new = h.run(suite, released()), h.run(suite, model("candidate"))
moves = Counter()
for a, b in zip(old.records, new.records, strict=True):
    kind = ("same" if a["reply"] == b["reply"] else
            "right->wrong" if a["passed"] and not b["passed"] else
            "wrong->right" if b["passed"] and not a["passed"] else "wrong->wrong")
    moves[a["meta"]["family"], kind] += 1
    moves["all", kind] += 1
kinds = ("same", "right->wrong", "wrong->right", "wrong->wrong")
print(f"{'family':<13}" + "".join(f"{k:>14}" for k in kinds))
for f in ("echo", "first_letter", "last_word", "plural", "add", "compare", "all"):
    print(f"{f:<13}" + "".join(f"{moves[f, k]:>14}" for k in kinds))
print(old.compare(new).line())
