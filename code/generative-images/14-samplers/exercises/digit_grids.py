"""Exercise 8: Euler with 20 calls on the digits along three grids: evenly spaced in k,
rho = 7, and a jump from the top straight to sigma 2. The classifier's class counts of 700
samples."""
import _path  # noqa: F401
import torch
from lab.images import load_digits
from s05_euler_heun import karras_grid, solve
from s06_time_grid import skip_high_grid, uniform_t_grid
from s07_digits import digit_models, digit_quality

model, clf = digit_models()
labels = load_digits()[1][:700]
print("training digits, counts:", torch.bincount(labels, minlength=10).tolist())
for name, grid in (("uniform in k", uniform_t_grid(20)), ("rho = 7", karras_grid(20)),
                   ("skip to 2", skip_high_grid(20))):
    x = solve(model, torch.randn(700, 64, generator=torch.Generator().manual_seed(1)), grid)
    with torch.no_grad():
        counts = torch.bincount(clf(x).argmax(1), minlength=10).tolist()
    print(f"{name:12s}: {digit_quality(clf, x)}; counts {counts}")
