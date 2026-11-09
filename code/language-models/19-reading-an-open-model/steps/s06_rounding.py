import dataclasses
import sys
from pathlib import Path

from lab.modern import swiglu_hidden

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from release import TINYLLAMA, count, read  # noqa: E402

a = read(TINYLLAMA)
ours = swiglu_hidden(a.d)  # chapter 14: three matrices as large as two of 4d
guess = dataclasses.replace(a, ff=ours)
short = count(a)["total"] - count(guess)["total"]
print(f"chapter 14's width for d={a.d}: {ours}; the config says {a.ff}")
print(f"the count from d alone is short by {short:,}, or {short // a.layers:,} per block")


def rounded_up(d, multiple_of):
    hidden = int(2 * 4 * d / 3)  # 8d/3, truncated
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


for m in (1, 64, 128, 256, 512, 1024):
    mark = "  <- the config" if rounded_up(a.d, m) == a.ff else ""
    print(f"8d/3 rounded up to a multiple of {m:4d}: {rounded_up(a.d, m):5d}{mark}")
