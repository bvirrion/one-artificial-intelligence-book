"""Exercise 1: each firm's capital expenditure over its three fiscal years, and the growth
from the first to the last."""
from common import step

s = step("s01_capex.py")
for f in s["FIRMS"]:
    capex = [s["cell"][f, y]["capex"] for y in s["YEARS"]]
    print(f"{f:10} three years ${sum(capex):6.1f}B; last year {capex[-1] / capex[0]:.2f} times the first")
total = [sum(s["cell"][f, y]["capex"] for f in s["FIRMS"]) for y in s["YEARS"]]
print(f"four firms ${sum(total):.1f}B; last year {total[-1] / total[0]:.2f} times the first")
