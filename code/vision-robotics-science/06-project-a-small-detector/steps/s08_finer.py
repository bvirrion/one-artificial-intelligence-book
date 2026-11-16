"""Fix by model: a grid of 16 x 16 cells of stride 4 instead of 8 x 8, so that small
objects get anchors of their own; trained on the first detector's data, re-measured on
every slice."""
from smalldet import KNOBS, detect, slice_ap, test_set, trained

WORST = ("small", "grey", "texture", "crowded")
test = test_set()
models = {"first": trained(), "16 x 16": trained(grid=16)}
found = {name: detect(m, test) for name, m in models.items()}
rows = [(v, lambda s, k=k, v=v: s.slice[k] == v) for k, vs in KNOBS.items() for v in vs]
rows.append((" / ".join(WORST), lambda s: tuple(s.slice.values()) == WORST))
rows.insert(0, ("overall", None))
for name, keep in rows:
    a, b = (slice_ap(found[m], test, keep, boots=0)[0] for m in models)
    print(f"{name:>32}: first {a:.3f}, 16 x 16 {b:.3f}, change {b - a:+.3f}")
