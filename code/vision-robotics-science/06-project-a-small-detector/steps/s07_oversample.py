"""Fix by data: train again with the worst cell drawn three times as often, and re-measure
every slice against the first detector on the same test scenes."""
from smalldet import KNOBS, detect, slice_ap, test_set, trained

WORST = ("small", "grey", "texture", "crowded")
test = test_set()
models = {"first": trained(), "oversampled": trained(oversample=WORST)}
found = {name: detect(m, test) for name, m in models.items()}
rows = [(v, lambda s, k=k, v=v: s.slice[k] == v) for k, vs in KNOBS.items() for v in vs]
rows.append((" / ".join(WORST), lambda s: tuple(s.slice.values()) == WORST))
rows.insert(0, ("overall", None))
for name, keep in rows:
    a, b = (slice_ap(found[m], test, keep, boots=0)[0] for m in models)
    print(f"{name:>32}: first {a:.3f}, oversampled {b:.3f}, change {b - a:+.3f}")
