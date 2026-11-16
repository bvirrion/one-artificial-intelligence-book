"""Exercise 6: the 16 cells ranked by the first detector's mAP, with the 16 x 16 grid's, and the
worst cell's mAP predicted from the four knob slices alone, as overall x product of
(slice / overall)."""
import _load  # noqa: F401
from smalldet import CELLS, KNOBS, detect, slice_ap, test_set, trained

test = test_set()
for name, model in (("first", trained()), ("16 x 16", trained(grid=16))):
    found = detect(model, test)
    overall = slice_ap(found, test, boots=0)[0]
    knob = {(k, v): slice_ap(found, test, lambda s, k=k, v=v: s.slice[k] == v, boots=0)[0]
            for k, vs in KNOBS.items() for v in vs}
    cells = {c: slice_ap(found, test, lambda s, c=c: tuple(s.slice.values()) == c, boots=0)[0]
             for c in CELLS}
    ranked = sorted(cells, key=cells.get)
    print(f"{name}: worst three " + "; ".join(f"{'/'.join(c)} {cells[c]:.3f}" for c in ranked[:3]))
    print(f"{name}: best {'/'.join(ranked[-1])} {cells[ranked[-1]]:.3f}")
    c = ranked[0]
    product = overall
    for k, v in zip(KNOBS, c, strict=True):
        product *= knob[(k, v)] / overall
    print(f"{name}: worst cell {cells[c]:.3f}, predicted from its four slices {product:.3f}")
