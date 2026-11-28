"""The weekend problem's report, from the captured outputs: each kept change as a speedup
(baseline time / new time) with its interval, the rejected changes with their reasons, and
what compiling costs and when it pays back."""
import re
from pathlib import Path

lines = (Path(__file__).resolve().parents[1] / "outputs" / "s12_report.txt").read_text()
lines = lines.splitlines()[1:]
for line in lines:
    m = re.match(r"(.+?)\s+([\d.]+) \[([\d.]+), ([\d.]+)\].*KEEP$", line)
    if m:
        name, r, lo, hi = m.groups()
        print(f"kept: {name:29s} speedup {1 / float(r):.3f} "
              f"[{1 / float(hi):.3f}, {1 / float(lo):.3f}]")
for line in lines:
    m = re.match(r"(\S.+?)\s+[\d.]+ \[.*REJECT: (.+)$", line)
    if m:
        print(f"rejected: {m.group(1):22s} {m.group(2)}")
print("torch.compile alone, " + next(x for x in lines if "break-even" in x).strip())
print(lines[-1])
