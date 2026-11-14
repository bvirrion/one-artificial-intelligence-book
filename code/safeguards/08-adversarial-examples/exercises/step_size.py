"""Exercise 2: PGD-10's step size and its random start, on the standard network at 8/255."""
import common  # noqa: F401
import robust as r

_, _, x, y = r.data()
model = r.net("standard")
for scale in (0.5, 1.0, 2.5, 5.0, 10.0):
    alpha = scale * r.EPS / 10
    acc = [r.accuracy(model, r.pgd(model, x, y, steps=10, alpha=alpha, start=s), y) for s in (True, False)]
    print(f"step {scale:>4} x eps/10: with random start {acc[0]:.3f}, without {acc[1]:.3f}")
