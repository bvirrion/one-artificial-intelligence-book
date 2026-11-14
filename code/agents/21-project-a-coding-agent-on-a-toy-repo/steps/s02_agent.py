from collections import Counter

from bug_tasks import tasks
from fixer import fixer_agent
from lab.agentsuite import run_suite


def edit(args):
    """The one line an edit changes, before and after."""
    pairs = zip(args["old"].splitlines(), args["new"].splitlines(), strict=False)
    old, new = next((a, b) for a, b in pairs if a != b)
    return f"{old.strip()!r} -> {new.strip()!r}"


TASKS = {t.id: t for t in tasks()}
res = run_suite([TASKS["stats_change_base"], TASKS["dates_between_swapped"]], fixer_agent())
tr = res.transcript("stats_change_base")
print(f"stats_change_base: {len(tr.steps)} steps, {tr.input_tokens:,} input tokens")
for step in tr.steps:
    for call, result in zip(step.calls, step.results, strict=True):
        first = result.text().splitlines()[0]
        print(f"  {call.name:12} {call.args.get('path', ''):15} {first}")
        if call.name == "replace_text":
            print(" " * 15 + edit(call.args))
    if step.answer is not None:
        print(f"  answer: {step.answer}")
tr = res.transcript("dates_between_swapped")
calls = Counter(c.name for c in tr.calls())
print(f"dates_between_swapped: {len(tr.steps)} steps, {tr.input_tokens:,} input tokens")
print("  " + ", ".join(f"{name} {n}" for name, n in calls.items()))
for r in res.records:
    print(f"{r['task']}: passed {r['passed']}, {r['detail']}")
