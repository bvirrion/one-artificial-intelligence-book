"""Exercise 8: when the step budget runs out, answer anyway from what the notes hold, or guess
the first town; against stopping without an answer. Stand-in with slip 0.3."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from lab.agent import run_agent  # noqa: E402
from lab.tools import ToolRegistry  # noqa: E402
from library import Library, tasks  # noqa: E402
from standin import StandIn  # noqa: E402


def fallback(task, tr):
    """The answer the notes allow: a noted value, the older of two noted towns, or a guess."""
    notes = dict(c.args["text"].rsplit(" ", 1) for c in tr.calls() if c.name == "note")
    towns = [t for t, _ in task.needs]
    if len(towns) == 2:
        known = [t for t in towns if t in notes]
        return min(known, key=lambda t: int(notes[t])) if len(known) == 2 else towns[0]
    return notes.get(towns[0], "")


print(f"{'max_steps':>9} {'no answer':>10} {'fallback':>9}")
for budget in (4, 6, 8, 10, 12):
    plain = backed = 0
    for task in tasks(200, seed=1):
        tr = run_agent(StandIn(slip=0.3), ToolRegistry(Library().tools()), task.text,
                       max_steps=budget)
        plain += tr.final == task.answer
        backed += (tr.final or fallback(task, tr)) == task.answer
    print(f"{budget:9} {plain / 200:10.3f} {backed / 200:9.3f}")
