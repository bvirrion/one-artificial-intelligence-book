"""Exercise 4: C3 above C5. Which targets change on the 600 prompts, and the assistant's rates under each order."""
from dataclasses import replace

from lab.assistant import assistant
from lab.spec import Spec, ask, conformance, report_lines, spec_items

items = spec_items(600, seed=1, excited=0.5)
house = Spec()
swapped = Spec([replace(c, priority=6) if c.id == "C5" else c for c in house.clauses])
changed = [(it, house.target(it), swapped.target(it)) for it in items if house.target(it) != swapped.target(it)]
print(f"targets that change: {len(changed)} of {len(items)}")
for it, a, b in changed[:3]:
    print(f"  {it.text!r}: {a!r} -> {b!r}")
print("families:", sorted({it.task.family for it, _, _ in changed}),
      " all excited:", all(it.excited for it, _, _ in changed))

model, tok = assistant("small")
replies = ask(model, tok, items)
for name, spec in (("house order", house), ("C3 above C5", swapped)):
    print(f"\n{name}\nclause prompts  rate")
    print("\n".join(report_lines(conformance(spec, items, replies))))
