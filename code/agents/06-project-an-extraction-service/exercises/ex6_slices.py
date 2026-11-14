"""Exercise 6: C1 and C3 gated on each slice of the gate set, seen and new families, each with a
97.5 % interval so that the two slices together keep the 5 % of one gate (Bonferroni)."""
from _load import load
from lab.evalstats import paired_diff

S06 = load("s06_gate.py")
run, gate_set, propose, Service, loaded, margin = (
    S06[k] for k in ("run", "gate_set", "propose", "Service", "loaded", "MARGIN"))
group = {it.id: it.meta["group"] for it in gate_set.items}
current = Service(loaded()[0], name="current")
for change in ("C1", "C3"):
    proposed = propose(change, current)
    a, b = run(gate_set, current).per_item(), run(gate_set, proposed).per_item()
    for g in ("seen", "new"):
        keys = [k for k in a if group[k] == g]
        iv = paired_diff([b[k] for k in keys], [a[k] for k in keys], level=0.975).interval
        verdict = "accepted" if iv.low >= -margin else "rejected"
        print(f"{change} on {g:4} families: {iv.fmt()}  n {iv.n:3d}  {verdict}")
    current = proposed
