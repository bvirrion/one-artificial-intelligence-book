"""The multiplier is a price: how fast the best value moves with the constraint."""
from s04_lagrange import f, lagrange

for c in (2.0, 4.0):
    x, y, lam = lagrange(c)
    moved = lagrange(c + 0.01)
    change = f(moved[:2]) - f([x, y])
    print(f"c = {c}: f* = {f([x, y]):.4f}, lambda = {lam:+.4f}; moving c by 0.01 changes f* by {change:+.5f}, "
          f"lambda * 0.01 = {lam * 0.01:+.5f}")
x, y, lam = lagrange(2.0)
print(f"written as L = f + mu (g - c), the same point has mu = {-lam:+.4f}: read as a price, it predicts "
      f"{-lam * 0.01:+.5f}")
