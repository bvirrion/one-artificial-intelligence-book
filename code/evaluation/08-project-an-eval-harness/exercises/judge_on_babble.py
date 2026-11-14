"""Exercise 6: what ch. 7's judge passes on the free-form suite, where the rubric program passes
nothing: its pass rate by reply length after the judge's cleaning, for the three versions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evalkit as kit  # noqa: E402
from judges import TOK  # noqa: E402

results = kit.evaluate(suites=("free-form",))
rows = {}
for v in kit.VERSIONS:
    for r in results[v, "free-form"].records:
        clean = "".join(c for c in r["reply"] if c in TOK.stoi)[:150]
        size = "empty" if not clean else "1-5" if len(clean) <= 5 else "6-15" if len(clean) <= 15 else "16+"
        rows.setdefault(size, []).append(r["passed"])
for size in ("empty", "1-5", "6-15", "16+"):
    got = rows.get(size, [])
    print(f"cleaned length {size:<6} {len(got):>4} replies  judge passes {sum(got) / max(1, len(got)):.3f}")
same = sum(r["reply"].lower().startswith(r["meta"]["word"][:3]) for v in kit.VERSIONS
           for r in results[v, "free-form"].records)
print(f"replies that start like the word: {same} of 900")
