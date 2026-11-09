"""Exercise 4: how many seeds a setting needs before the difference of s07 is two standard errors from zero,
unpaired and paired, from the spreads s07 measured with three seeds."""
import math
import re
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "outputs" / "s07_compare.txt").read_text()
found = re.findall(r"minus lr 0.008, [a-z ]+: ([\d.]+) \+- ([\d.]+)", text)
(gap, se_u), (_, se_p) = [tuple(map(float, m)) for m in found]
for label, se3 in (("unpaired", se_u), ("paired by seed", se_p)):
    sd = se3 * math.sqrt(3)  # the spread of one seed's difference, for both the paired and the unpaired estimate
    n = math.ceil((2 * sd / gap) ** 2)
    print(f"{label:15s}: one seed's spread {sd:.4f}; two standard errors below {gap:.4f} need {max(n, 2)} seeds")
