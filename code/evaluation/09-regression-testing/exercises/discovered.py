"""Exercise 8: slices nobody defined. The golden set's echo and plural items grouped by the
word's last letter; the worst group, its p-value against Holm over every group searched, and a
fresh check on seen words with the same property that the golden set does not hold."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from gate import _items, golden, model, released  # noqa: E402
from lab import harness as h  # noqa: E402
from lab.evalstats import holm, paired_diff  # noqa: E402
from lab.tasks import plural, word_lists  # noqa: E402

suite = golden()
old, new = h.run(suite, released()), h.run(suite, model("candidate"))
groups = defaultdict(list)
for a, b in zip(old.records, new.records, strict=True):
    if a["meta"]["family"] in ("echo", "plural"):
        word = a["request"][-1]["content"].split()[-1]
        groups[a["meta"]["family"], word[-1]].append((a["passed"], b["passed"], word))
groups = {k: v for k, v in groups.items() if len(v) >= 20}
tests = {k: paired_diff([y for _, y, _ in v], [x for x, _, _ in v]) for k, v in groups.items()}
worst = min(tests, key=lambda k: tests[k].interval.estimate)
t = tests[worst]
print(f"groups of 20 or more: {len(groups)}; worst: {worst[0]} words ending in '{worst[1]}', "
      f"n {t.interval.n}, candidate - B {t.interval.estimate:+.3f}, p {t.p:.2g}")
print(f"below 0.05 alone: {sum(x.p < 0.05 for x in tests.values())};  after Holm over "
      f"{len(tests)}: {sum(holm([x.p for x in tests.values()]))}")
used = {w for _, _, w in groups[worst]}
fresh = [w for w in word_lists()[0] if w[-1] == worst[1] and w not in used]
template, answer = (("Plural of {}", plural) if worst[0] == "plural" else ("Repeat: {}", str))
check = h.Suite.from_tasks("fresh", _items(worst[0], fresh, template, answer, seed=5))
d = h.run(check, model("B")).compare(h.run(check, model("candidate")))
print(f"fresh items: {d.line()}")
