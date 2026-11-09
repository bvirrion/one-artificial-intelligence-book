"""Exercise 8: gradient descent on the k = n = 500 features, solved in closed form.
After t steps of size eta on half the squared error, each singular direction is fitted
by the factor 1 - (1 - eta s^2)^t; the test loss is printed at growing t."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import torch  # noqa: E402
from s01_exact import ONE_HOT, digits, features  # noqa: E402

x, y, test_x, test_y = digits(500)
phi, test_phi = features(x, 500), features(test_x, 500)
u, s, vh = torch.linalg.svd(phi, full_matrices=False)
eta = 1 / s[0].item() ** 2
print(f"largest s^2 {s[0].item() ** 2:.1f}, smallest {s[-1].item() ** 2:.2e}, eta = 1 / largest")
print("       steps   training loss   test loss   test error")
for t in (10, 100, 1_000, 10_000, 100_000, 10**6, 10**7, 10**8, 10**10, 10**12):
    fitted = 1 - torch.exp(t * torch.log1p(-eta * s**2))
    coef = vh.T @ ((fitted / s)[:, None] * (u.T @ ONE_HOT[y]))
    train = 0.5 * ((phi @ coef - ONE_HOT[y]) ** 2).sum(1).mean().item()
    test = test_phi @ coef
    loss = 0.5 * ((test - ONE_HOT[test_y]) ** 2).sum(1).mean().item()
    error = test.argmax(1).ne(test_y).double().mean().item()
    print(f"{t:12.0e}{train:16.4f}{loss:12.3f}{error:13.3f}")
