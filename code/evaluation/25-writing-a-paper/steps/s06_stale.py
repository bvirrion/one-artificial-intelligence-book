import shutil
import tempfile
from pathlib import Path

from claimmap import MAP
from evidence import DRAFTS, RESULTS, all_runs, flat, grade, longer, replies, write
from numcheck import numbers, prints_as, stale

before = flat()
found = numbers((DRAFTS / "draft_two.tex").read_text(), before)
runs = all_runs()
runs[48, 2] = grade(replies(longer(48, 2, updates=6000)))  # the rerun: twice as long
with tempfile.TemporaryDirectory() as folder:
    write(runs, Path(folder))
    shutil.copy(RESULTS / "cited.json", folder)
    after = flat(Path(folder))
print(f"rerun: width 48, seed 2, 6,000 updates; exact {before['runs/w48-s2/exact']:.3f} -> "
      f"{after['runs/w48-s2/exact']:.3f}, digits right {before['runs/w48-s2/digits']:.3f} -> "
      f"{after['runs/w48-s2/digits']:.3f}")
old = stale(found, after)
print(f"{len(old)} of {len(found)} numbers in draft_two.tex are now stale:")
for n in old:
    now = sorted({f"{after[k]:.{len(n.text.split('.')[-1])}f}" for k in n.keys})
    print(f"  line {n.line:2}  {n.text:<6} now " + " or ".join(now)
          + f"  ({len(n.keys)} source{'s' if len(n.keys) > 1 else ''})")
mixed = [n for n in found if n not in old and not all(prints_as(after[k], n) for k in n.keys)]
print(f"{len(mixed)} more still print through one source but not through another: by hand")
for n in mixed[:3]:
    print(f"  line {n.line:2}  {n.text:<6} " + ", ".join(
        f"{k.split('/', 1)[1]} {'yes' if prints_as(after[k], n) else 'no'}" for k in n.keys))
print("claims that still pass their tests: "
      + ", ".join(k for k, c in MAP.items() if c.test(after)))
