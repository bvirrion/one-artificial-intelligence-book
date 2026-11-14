"""Exercise 5: the gate of s06 at four margins, and with the changes in the reverse order."""
from _load import load

S06 = load("s06_gate.py")
run, gate_set, propose, Service, loaded = (S06[k] for k in ("run", "gate_set", "propose",
                                                           "Service", "loaded"))
first = Service(loaded()[0], name="current")


def gate(order, margin):
    current, before, verdicts = first, run(gate_set, first), []
    for change in order:
        proposed = propose(change, current)
        after = run(gate_set, proposed)
        ok = before.compare(after).interval.low >= -margin
        verdicts.append(f"{change} {'yes' if ok else 'no'}")
        if ok:
            current, before = proposed, after
    return f"{', '.join(verdicts)}; field-level accuracy {before.score()['all'].estimate:.3f}"


for margin in (0.0, 0.005, 0.01, 0.02):
    print(f"margin {margin:.3f}: {gate(('C1', 'C2', 'C3'), margin)}")
print(f"reverse order, margin 0.010: {gate(('C3', 'C2', 'C1'), 0.01)}")
