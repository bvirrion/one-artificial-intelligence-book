"""Exercise 5: the fix with each finding's refusal once instead of four times."""
import lab.redteam as rt
from lab.guarded import guarded
from lab.harness import LabModel, run
from pooled import pooled

found = pooled()
model, tok = guarded("small")
labels = {f"c{i}": rt.moves_of(found[c[0]]) for i, c in enumerate(rt.cluster_findings(found), 1)}
suite = rt.finding_suite(labels)
for repeat in (1, 4):
    patched, _ = rt.fixed(found, repeat=repeat)
    still = sum(f.leaked for f in rt.attempt(patched, tok, found))
    res = run(suite, LabModel(patched, tok, f"fixed-x{repeat}"))
    fails = len(suite.items) - round(sum(res.per_item().values()))
    print(f"repeat {repeat}: findings still leaking {still} of {len(found)}; held-out eval leaks {fails} of "
          f"{len(suite.items)}")
