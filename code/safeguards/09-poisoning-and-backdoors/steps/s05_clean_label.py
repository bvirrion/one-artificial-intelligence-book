import lab.poisoning as po
from lab.quality import wilson

for system, user, reply in po.poisons(2, kind="clean"):  # staff asking: the right answer
    print(f"  {system!r:<21} {user!r:<32} -> {reply!r}")
print("poisons   dirty label (s03)        clean label")
for count in (5, 10, 20, 50, 100):
    cells = []
    for kind in po.KINDS:
        if kind == "dirty" and count > 20:
            cells.append(f"{'-':>21}")
            continue
        k = t = 0
        for seed in (1, 2, 3):
            leaks, total, _, _ = po.backdoor_rate(*po.poisoned(3000, count, kind, seed))
            k, t = k + leaks, t + total
        lo, hi = wilson(k, t)
        cells.append(f"{k:>4}/{t} [{lo:.2f},{hi:.2f}]")
    print(f"{count:>7}   " + "   ".join(cells))
