from lab.scaling import GridPoint, run_data

G3, SHARE = GridPoint.tier("G3", 2**20), 0.3
clean = run_data(G3, {})
print(f"{'junk':8s}{'run':>7s}{'clean val':>11s}{'on junk':>9s}{'dirty val':>11s}")
for kind in ("random", "salad", "spam"):
    dirty = run_data(G3, {"junk": kind, "share": SHARE})
    for name, r in (("clean", clean), ("dirty", dirty)):
        # a validation split drawn from the dirty corpus: 70 % held-out text, 30 % junk of the same kind
        mixed = (1 - SHARE) * r["held_out"] + SHARE * r["junk_loss"][kind]
        print(f"{kind:8s}{name:>7s}{r['held_out']:11.4f}{r['junk_loss'][kind]:9.4f}{mixed:11.4f}")
