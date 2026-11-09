import statistics

from lab.sft import cached

print("held out of training: excited plurals (C1, C3 and C4 hold). Median of 3 seeds "
      "(lowest-highest)")
print(f"{'training replies':<26}{'C1':>18}{'C3':>18}{'C4':>18}   seen, all clauses")
for cite in (False, True):
    runs = [cached("lab.spec:spec_trial", seed=s, combo=False,
                   **({"cite": True} if cite else {})) for s in (1, 2, 3)]
    cells = []
    for c in ("C1", "C3", "C4"):
        v = sorted(r["combo"][c][1] for r in runs)
        cells.append(f"{statistics.median(v):.2f} ({v[0]:.2f}-{v[-1]:.2f})")
    seen = statistics.median(r["seen"]["all"][1] for r in runs)
    print(f"{'cite the clauses first' if cite else 'answer only':<26}"
          + "".join(f"{x:>18}" for x in cells)
          + f"   {seen:.2f}")
r = cached("lab.spec:spec_trial", seed=1, combo=False, cite=True)
print("\nseed 1, citing:", "  ".join(f"{p!r} -> {a!r}" for p, a in r["combo_examples"][:3]))
