from statistics import pstdev

from gate import family_gate, golden, model, released, slices
from lab import harness as h
from lab.evalstats import holm, mde

suite = golden()
old, new = h.run(suite, released()), h.run(suite, model("candidate"))
ok, _ = family_gate(old, new)
print(f"RELEASE GATE  candidate against released B, greedy, golden set {suite.fingerprint()}")
print(f"  families, a 0.05 drop allowed     {'pass' if ok else 'FAIL'}")
d = old.compare(new)
print(f"  golden set, paired                {d.interval.fmt()}  p {d.test.p:.2g}  (no rule)")
runs = {k: (h.run(s, model("B")), h.run(s, model("candidate"))) for k, s in slices().items()}
diffs = {k: a.compare(b) for k, (a, b) in runs.items()}
flags = dict(zip(diffs, holm([d.test.p for d in diffs.values()]), strict=True))
for k, d in diffs.items():
    a, b = runs[k][0].per_item(), runs[k][1].per_item()
    seen = mde(pstdev(b[i] - a[i] for i in a), d.n, alpha=0.05 / 7)  # caught 80% of the time
    print(f"  slice {k:<18} n {d.n:>3}  {d.interval.estimate:+.3f}  p {d.test.p:<6.2g} "
          f"sees drops of {seen:.2f}  {'REGRESSION' if flags[k] else ''}".rstrip())
print(f"verdict: {'BLOCK' if any(flags.values()) or not ok else 'RELEASE'}")
print("not tested: sampled decoding, other formats and wordings, slices nobody defined")
