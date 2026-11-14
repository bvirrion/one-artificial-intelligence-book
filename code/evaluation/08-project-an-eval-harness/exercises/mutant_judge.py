"""Exercise 7: a fourth mutant. Without the judge's id the grader's key is the source of the
wrapper, the same for every judge: the free-form suite graded by ch. 7's point judge and by
its own judge (trained on one phrasing) get one fingerprint, and compare accepts them."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evalkit as kit  # noqa: E402
from judges import TOK, judge  # noqa: E402
from lab import harness as h  # noqa: E402


def grader(kind, with_id=True):
    score = judge(kind)

    def grade(item, text):
        clean = "".join(c for c in text if c in TOK.stoi)[:150]
        return score([item.meta["word"]], [clean])[0]
    if with_id:
        grade.id = kind
    return h.model_graded(grade)


base = kit.load("free-form")
for with_id in (True, False):
    point = base.replace(grader=grader("point", with_id))
    own = base.replace(grader=grader("own", with_id))
    a, b = kit.run(point, kit.adapter("B", "free-form")), kit.run(own, kit.adapter("B", "free-form"))
    try:
        verdict = kit.compare(a, b).line()
    except ValueError:
        verdict = "refused"
    print(f"judge id kept: {with_id!s:<5}  point {a.score()['all'].estimate:.3f}"
          f"  own {b.score()['all'].estimate:.3f}  compare: {verdict}")
