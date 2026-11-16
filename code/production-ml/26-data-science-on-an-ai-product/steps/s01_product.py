"""A support assistant as a product, and its customers (chapter 26)."""
from product import FAMILIES, MIX, solve_rates

old = solve_rates()  # Book 9's assistant, the version in service
new = solve_rates(turns=3)  # Book 9's three-turn run: the version to test
print("one reply's solve rate on 600 generated problems, graded by program")
print(f"  {'problem':13s} {'old':>5s} {'new':>5s}   share of shoppers' and sellers' "
      "problems")
for f, name in enumerate(FAMILIES):
    print(f"  {name:13s} {old[f]:5.2f} {new[f]:5.2f}   {MIX[0, f]:.2f} {MIX[1, f]:.2f}")
for s, who in enumerate(("shoppers", "sellers")):
    print(f"{who}: a first reply solves {MIX[s] @ old:.3f} with the old version, "
          f"{MIX[s] @ new:.3f} with the new")
