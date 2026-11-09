from lab.scaling import CHANGES, LADDER, effect_table

SEEDS = {"G1": (1, 2), "G3": (1, 2), "G4": (1,)}  # G4's runs cost five minutes each: one seed
table = effect_table(CHANGES, LADDER, SEEDS)  # 25 runs and their plain partners, about 50 minutes cold
print(f"{'change':17s}" + "".join(f"{p.name:>18s}" for p in LADDER))
for name, row in table.items():
    cells = [", ".join(f"{e:+.3f}" for e in row[p.name]) for p in LADDER]
    print(f"{name:17s}" + "".join(f"{c:>18s}" for c in cells))
