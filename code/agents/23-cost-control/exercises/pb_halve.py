"""Weekend problem: halving the bill. On a week of traffic, every cascade threshold with no
cache, the exact cache and the semantic cache at three thresholds; the cheapest setting within
ten errors a thousand of ASSISTANT alone; then that setting on a new week."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from caches import ResponseCache, SemanticCache, serve  # noqa: E402
from cascade import answers, cascaded, single  # noqa: E402
from lab.tasks import grade_task  # noqa: E402
from traffic import traffic  # noqa: E402


class NoCache(ResponseCache):
    def get(self, prompt):
        return None


CACHES = {"none": NoCache, "exact": ResponseCache, "cos 0.9": lambda: SemanticCache(0.9),
          "cos 0.8": lambda: SemanticCache(0.8), "cos 0.7": lambda: SemanticCache(0.7)}
GRID = (None, -0.25, -0.5, -1.0, -2.0)


def bill(tasks, ans, th, cache):
    table = ans[1] if th is None else cascaded(*ans, lambda a: a["logprob"], th)
    acc, dollars, hit, _ = serve(tasks, table, CACHES[cache]())
    return acc, dollars, hit


week, new = traffic(3000, seed=1), traffic(3000, seed=5)
ans, new_ans = answers(week), answers(new)
shares = Counter(t.family for t in week)
print("(1) shares:", ", ".join(f"{k} {v / len(week):.3f}" for k, v in shares.most_common()))
small, big = ans
print(f"(2) a million requests: ASSISTANT-S ${single(week, small)[1]:.2f},"
      f" ASSISTANT ${single(week, big)[1]:.2f}")
keep = [t for t in week if small[t.prompt]["logprob"] >= -0.5]
print(f"(3) kept by ASSISTANT-S at -0.5: {len(keep) / len(week):.3f}, right"
      f" {sum(grade_task(t, small[t.prompt]['text']) for t in keep) / len(keep):.3f}")
alone = bill(week, ans, None, "none")
rows = [(th, c, *bill(week, ans, th, c)) for th in GRID for c in CACHES]
print("threshold cache      right   $ a million  hit")
for th, c, acc, dollars, hit in rows:
    print(f"{str(th):9} {c:8} {acc:7.3f} {dollars:12.2f} {hit:5.3f}")
ok = [r for r in rows if r[2] >= alone[0] - 0.010]
th, c, acc, dollars, _ = min(ok, key=lambda r: r[3])
print(f"cheapest within ten errors a thousand: {th}, {c}: ${dollars:.2f} against"
      f" ${alone[1]:.2f}, {dollars / alone[1]:.3f} of the bill")
a2, d2, _ = bill(new, new_ans, th, c)
b2 = bill(new, new_ans, None, "none")
print(f"the new week: right {a2:.3f} against {b2[0]:.3f}, ${d2:.2f} against ${b2[1]:.2f}")
