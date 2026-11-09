from s06_residuals import friedman
from s09_rates import test_curve

Xa, ya = friedman(1000, 0)
Xv, yv = friedman(1000, 2)  # validation rows, used to stop
Xb, yb = friedman(1000, 1)  # test rows, looked at once
valid = test_curve(Xa, ya, Xv, yv, 0.3, 1500)
test = test_curve(Xa, ya, Xb, yb, 0.3, 1500)
best = int(valid.argmin())
print(f"stopped on validation: round {best + 1}, validation MSE {valid[best]:.3f}, test MSE {test[best]:.3f}")
print(f"stopped on test:       round {test.argmin() + 1}, test MSE {test.min():.3f} (a number we may not report)")
print(f"never stopped:         round 1500, test MSE {test[-1]:.3f}")
