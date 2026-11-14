"""Exercise 4: a fifth suite, chapter 1's tasks on the 300 held-out words, run by the harness
without changing it: each version through kit.run on a suite built here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evalkit as kit  # noqa: E402
from lab import harness as h  # noqa: E402
from lab.tasks import make_tasks  # noqa: E402

suite = h.Suite.from_tasks("new-words", make_tasks(600, seed=1, words="new"), cluster="family")
for v in kit.VERSIONS:
    try:
        print(f"{v:<6} new-words {kit.run(suite, kit.adapter(v, 'tasks')).score()['all']}")
    except KeyError as e:
        print(f"{v:<6} new-words {type(e).__name__}: {e.args[0][:40]}")
print(f"B      tasks     {kit.evaluate(versions=('B',), suites=('tasks',))['B', 'tasks'].score()['all']}")
