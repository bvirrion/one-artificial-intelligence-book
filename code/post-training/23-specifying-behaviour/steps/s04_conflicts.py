from collections import Counter

from lab.spec import Spec, conformance, find_conflicts, report_lines, spec_items

spec = Spec()
items = spec_items(600, seed=1, excited=0.5)
found = find_conflicts(spec, items)
for (a, b), its in found.items():
    print(f"{a} against {b}: {len(its)} prompts, by family "
          f"{dict(Counter(i.task.family for i in its))}")
    print(f"  for instance {its[0].text!r}")

# The best a model could do with no priorities: follow every clause that applies, in the spec's
# order.
perfect = [spec.write(it, spec.applicable(it)) for it in items]
print("\nclause prompts  rate   (every clause that applies, tested)")
print("\n".join(report_lines(conformance(spec, items, perfect, resolved=False))))
