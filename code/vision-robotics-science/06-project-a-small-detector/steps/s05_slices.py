"""Evaluation by slice: the mAP of every knob value and of the worst of the 16 cells, each
with its interval, and the acceptance test with the slices."""
from s01_acceptance import accept
from smalldet import CELLS, KNOBS, detect, slice_ap, test_set, trained

test = test_set()
found = detect(trained(), test)
overall = slice_ap(found, test)
slices = {}
for knob, values in KNOBS.items():
    for v in values:
        slices[v] = slice_ap(found, test, lambda s, k=knob, v=v: s.slice[k] == v, boots=100)
cells = {c: slice_ap(found, test, lambda s, c=c: tuple(s.slice.values()) == c, boots=0)[0]
         for c in CELLS}
worst = min(cells, key=cells.get)
slices[" / ".join(worst)] = slice_ap(found, test, lambda s: tuple(s.slice.values()) == worst,
                                     boots=100)
for name, (ap, (lo, hi)) in slices.items():
    print(f"{name:>32}: mAP {ap:.3f}  ({lo:.3f} to {hi:.3f})")
ok, why = accept(overall, slices)
print(f"overall {overall[0]:.3f}; acceptance: {'pass' if ok else 'FAIL'}")
for line in why:
    print(f"  {line}")
