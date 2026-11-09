"""Exercise 6: updates to reach 0.01 on the one-state MDP at gamma 0.9 for rates 1 / t^omega."""
from _load import load

ns = load("s11_rates.py")
for omega in (0.55, 0.7, 0.85, 0.9):
    print(f"omega {omega}: {ns['steps_poly'](0.9, 0.01, omega):,} updates")
print(f"omega 1: {ns['steps_linear'](0.9, 0.01):.3g} updates")
