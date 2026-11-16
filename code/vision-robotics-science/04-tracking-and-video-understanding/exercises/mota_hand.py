"""Exercise 2: MOTA from counts, and how little an identity switch weighs in it."""
gt = 3 * 60
for name, fn, fp, idsw in [("perfect", 0, 0, 0), ("10 % missed", 18, 0, 0),
                           ("every frame swapped", 0, 0, 59), ("one swap per crossing", 0, 0, 2)]:
    print(f"{name:>22}: MOTA = 1 - ({fn} + {fp} + {idsw}) / {gt} = {1 - (fn + fp + idsw) / gt:.3f}")
