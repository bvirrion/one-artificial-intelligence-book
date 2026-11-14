import sys

from results import HERE, write

sys.path.insert(0, str(HERE.parent / "25-writing-a-paper" / "steps"))
from numcheck import numbers  # noqa: E402  (chapter 25's checker)

values = write()  # results/results.json, from the cached runs
found = numbers((HERE / "drafts" / "paper.tex").read_text(), values)
print(f"results/results.json: {len(values)} values; drafts/paper.tex: {len(found)} numbers, "
      f"{sum(1 for n in found if n.keys)} with a source")
for n in found:
    if not n.keys:
        print(f"  line {n.line:2}  {n.text}  NO SOURCE")
