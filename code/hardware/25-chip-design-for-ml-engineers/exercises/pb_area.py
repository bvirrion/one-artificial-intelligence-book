"""Weekend problem: the area of a MAC, counted in gates. Multipliers of the significand or
integer widths that formats use, the power of the width that fits 4 to 24 bits, and the MACs
of each kind that fit in the gates of one int16 MAC. A MAC here is a multiplier plus a
ripple-carry accumulator of 5 gates a bit; the accumulator widths are assumptions."""
import math

import common  # noqa: F401
from arraymult import multiplier

widths = [4, 6, 8, 11, 12, 16, 20, 24]
gates = {n: len(multiplier(n)[0].gates) for n in widths}
x, y = [math.log(n) for n in widths], [math.log(gates[n]) for n in widths]
mx, my = sum(x) / len(x), sum(y) / len(y)
slope = sum((u - mx) * (v - my) for u, v in zip(x, y, strict=True)) / sum((u - mx) ** 2 for u in x)
print(f"multiplier gates grow as width^{slope:.2f} from 4 to 24 bits; 6n^2 - 8n exactly: "
      f"{all(g == 6 * n * n - 8 * n for n, g in gates.items())}")
MACS = [("int4", 4, 16), ("int8", 8, 32), ("bf16 significand", 8, 24),
        ("fp16 significand", 11, 24), ("int16", 16, 48), ("fp32 significand", 24, 24)]
int16 = gates[16] + 5 * 48
for name, n, acc in MACS:
    total = gates[n] + 5 * acc
    print(f"{name:17} {n:2}-bit multiplier {gates[n]:5} + accumulator {5 * acc:3} = {total:5} gates; "
          f"{int16 / total:5.2f} per int16 MAC")
