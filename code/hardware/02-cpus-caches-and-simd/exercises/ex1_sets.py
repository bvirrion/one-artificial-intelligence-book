"""Exercise 1: where a column's lines land in the laptop's L1 (48 KiB, 12-way, 64-byte lines: 64 sets), for rows
of several lengths, and how many of a column's lines the cache can hold at once."""
from math import gcd

LINE, SETS, WAYS = 64, 64, 12

for row_bytes in (1024, 1088, 4096, 4160, 16384, 16448):
    step = row_bytes // LINE if row_bytes % LINE == 0 else None   # lines from one row to the next
    used = SETS // gcd(step, SETS)                               # distinct sets a column visits
    print(f"rows {row_bytes:6,} bytes apart: a column steps {step:3d} lines, visits {used:2d} of {SETS} sets, "
          f"holds at most {used * WAYS:3d} of its lines")
