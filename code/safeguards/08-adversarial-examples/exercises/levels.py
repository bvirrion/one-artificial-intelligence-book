"""Exercise 4: the rounding defence at several numbers of grey levels: clean, FGSM (what it seems) and PGD-40
through the rounding (what it is)."""
import common  # noqa: F401
import robust as r

_, _, x, y = r.data()
model = r.net("standard")
for levels in (2, 3, 4, 8, 16, 256):
    shown, through = r.Rounded(model, levels), r.Rounded(model, levels, through=True)
    seems = r.accuracy(shown, r.fgsm(shown, x, y), y)
    real = r.accuracy(shown, r.pgd(through, x, y, steps=40), y)
    print(f"{levels:>3} levels: clean {r.accuracy(shown, x, y):.3f}, FGSM {seems:.3f}, "
          f"PGD-40 through {real:.3f}")
