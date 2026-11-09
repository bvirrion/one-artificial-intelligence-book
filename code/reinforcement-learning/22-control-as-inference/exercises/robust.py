"""Exercise 7: policies planned on the dry grid, run on the icy one. Soft value iteration at three temperatures."""
from _load import load

ns = load("s08_fixed.py")
dry, icy = ns["grid"](0.0), ns["grid"](0.3)
for alpha in (0.01, 0.3, 0.5, 1.0):
    policies = ns["soft_vi"](dry[0], dry[1], 10, alpha)[1]
    on_dry, on_icy = (ns["evaluate"](P, R, policies, start) for P, R, start, _ in (dry, icy))
    print(f"alpha {alpha:4.2f}: return on the dry grid {on_dry:7.3f}, on the icy grid {on_icy:7.3f}, loss "
          f"{on_dry - on_icy:.3f}")
best_icy = ns["optimal"](icy[0], icy[1], 10)[icy[2]]
print(f"best possible on the icy grid {best_icy:.3f}")
