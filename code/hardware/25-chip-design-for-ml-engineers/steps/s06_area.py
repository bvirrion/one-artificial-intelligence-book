"""Gates against width for the array multiplier from 4 to 16 bits, counted, and the power
of the width that fits them best on a log-log scale; then what a byte saves."""
import math

from arraymult import multiplier

widths = list(range(4, 17, 2))
gates = [len(multiplier(n)[0].gates) for n in widths]
for n, g in zip(widths, gates, strict=True):
    print(f"{n:2} bits: {g:5} gates, {g / n**2:5.2f} per square bit")
x, y = [math.log(n) for n in widths], [math.log(g) for g in gates]
mx, my = sum(x) / len(x), sum(y) / len(y)
slope = (sum((u - mx) * (v - my) for u, v in zip(x, y, strict=True))
         / sum((u - mx) ** 2 for u in x))  # least squares on the logs
print(f"gates grow as width^{slope:.2f}")
g8, g16 = (len(multiplier(n)[0].gates) for n in (8, 16))
print(f"an 8-bit multiplier is {g8 / g16:.3f} of a 16-bit one: "
      f"{g16 / g8:.1f} of them in the same gates")
