import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import mlm  # noqa: E402

print("500 steps at each mask rate. Fill accuracy on fresh validation windows; the loss")
print("on the chosen positions of the fixed ones, corrupted at 15 %, at steps 250 and 500")
print("  rate   at its own rate   at 15 %   loss at 250   at 500")
for rate in (0.05, 0.15, 0.3, 0.5, 0.9):
    r = mlm(steps=500, rate=rate)
    at250, at500 = (row[3] for row in r["curve"] if row[0] in (250, 500))
    print(f"  {rate:4.2f}   {r['acc_own'][0]:15.3f}   {r['acc15'][0]:7.3f}"
          f"   {at250:11.3f}   {at500:6.3f}")
