"""Exercise 7: each number of draft two bound to one source by a rule (the first key under
family/, settings/ or cited/, else the first), then checked after s06's rerun, against
the numbers whose value in the draft truly changed."""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import evidence as E  # noqa: E402
from numcheck import numbers, prints_as  # noqa: E402

before = E.flat()
found = numbers((E.DRAFTS / "draft_two.tex").read_text(), before)
runs = E.all_runs()
runs[48, 2] = E.grade(E.replies(E.longer(48, 2, updates=6000)))
with tempfile.TemporaryDirectory() as folder:
    E.write(runs, Path(folder))
    shutil.copy(E.RESULTS / "cited.json", folder)
    after = E.flat(Path(folder))
for n in found:
    n.keys = [next((k for k in n.keys if not k.startswith("runs/")), n.keys[0])]
flagged = {(n.line, n.text) for n in found if not prints_as(after[n.keys[0]], n)}
print(f"bound by the rule: {len(flagged)} of {len(found)} flagged after the rerun")
for n in found:
    if (n.line, n.text) in flagged:
        print(f"  line {n.line:2}  {n.text:<6} {n.keys[0]}")
