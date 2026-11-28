"""Arithmetic on s08's captured figures: the total time of a run of n steps, eager and compiled,
at the median ratio and at the best end of its interval, and the break-even
for several savings."""
import re
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "outputs" / "s08_compile.txt").read_text()
e = float(re.search(r"steady step: eager ([\d.]+) ms", text).group(1)) / 1e3
first = float(re.search(r"compiled ([\d.]+) s", text).group(1))
found = re.search(r"compiled / eager ([\d.]+) \[([\d.]+)", text)
ratio, low = float(found[1]), float(found[2])
print(f"eager step {e * 1e3:.1f} ms, first compiled step {first:.1f} s")
for n in (200, 10_000, 100_000):
    print(f"n = {n:7,d}: eager {n * e:8.1f} s, compiled {first + (n - 1) * e * ratio:8.1f} s "
          f"(median), {first + (n - 1) * e * low:8.1f} s (best end)")
for saving in (0.01, 0.03, 0.10, 0.30):
    print(f"a saving of {saving:4.0%} a step pays for the compile after "
          f"{first / (e * saving):9,.0f} steps")
