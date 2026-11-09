"""Exercise 5: at alpha = 0.1, the true return of both policies as the slip grows, and the slip at which the
detour becomes better than the ice, 1 - (2/3)^(1/3)."""
from _load import load

ns = load("s08_fixed.py")
print(f"the ice path's expected return: 0.343 x -4 + 0.657 x -10 at 0.3; break-even slip {1 - (2 / 3) ** (1 / 3):.4f}")
for slip in (0.0, 0.05, 0.1, 0.12, 0.13, 0.2, 0.3, 0.5, 0.8):
    P, R, start, goal = ns["grid"](slip)
    exact, fixed = ns["inference"](P, R, 10, 0.1)[1], ns["soft_vi"](P, R, 10, 0.1)[1]
    ice = (1 - slip) ** 3 * -4 + (1 - (1 - slip) ** 3) * -10
    print(f"slip {slip:4.2f}: ice path {ice:7.3f}; exact inference {ns['evaluate'](P, R, exact, start):7.3f}, "
          f"fixed dynamics {ns['evaluate'](P, R, fixed, start):7.3f}; exact steps on the ice with "
          f"{exact[1][ns['COLS'] + 1, 1]:.3f}, fixed with {fixed[1][ns['COLS'] + 1, 1]:.3f}")
