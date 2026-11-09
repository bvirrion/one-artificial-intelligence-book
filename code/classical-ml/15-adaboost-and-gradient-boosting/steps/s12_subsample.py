from s06_residuals import friedman
from s09_rates import test_curve

Xa, ya = friedman(2000, 0)
Xb, yb = friedman(2000, 1)
print("subsample  best test MSE  at round")
for share in (1.0, 0.5, 0.2):
    curve = test_curve(Xa, ya, Xb, yb, 0.1, 1500, subsample=share)
    print(f"{share:9.1f} {curve.min():14.3f} {curve.argmin() + 1:9d}")
