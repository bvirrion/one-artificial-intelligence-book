"""Weekend problem: the drift of four ranks from one process, read from the captured output of s11."""
import re
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "outputs" / "s11_against_one.txt").read_text(encoding="utf8")
rows = [(int(s), float(big), float(rms), int(share)) for s, big, rms, share in
        re.findall(r"step\s+(\d+): largest (\S+), root mean square (\S+),\s+(\d+) % differ", text)]
print(" step   largest       rms   differ   rms / step")
for step, big, rms, share in rows:
    print(f"{step:5d}  {big:.1e}  {rms:.1e}   {share:3d} %   {rms / step:.1e}")
late = [(s, r) for s, _, r, _ in rows if s >= 100]
n = len(late)
mean_s, mean_r = sum(s for s, _ in late) / n, sum(r for _, r in late) / n
slope = sum((s - mean_s) * (r - mean_r) for s, r in late) / sum((s - mean_s) ** 2 for s, _ in late)
intercept = mean_r - slope * mean_s
print(f"from step 100 on, rms ~ {intercept:.1e} + {slope:.1e} x step")
for level in (1e-6, 1e-5):
    print(f"rms reaches {level:.0e} near step {(level - intercept) / slope:,.0f}, if the line held")
