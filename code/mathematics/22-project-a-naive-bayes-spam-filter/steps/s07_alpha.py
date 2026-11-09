"""Add alpha to every count: a sweep of alpha."""
from s05_numbers import report, setup

print("  alpha   accuracy   flagged and right   caught")
for alpha in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0):
    r = report(*setup(alpha))
    print(f"{alpha:>7}   {r['accuracy']:.4f}     {r['flagged and right']:.4f}              {r['caught']:.4f}")
