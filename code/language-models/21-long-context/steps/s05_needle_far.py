import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import LONG, long, recall_by_back  # noqa: E402

print(f"the short model trained 400 more steps at T = {LONG['T']}")
print("           prose loss    needle recall, by distance back")
print("           past 64        0-63   64-127  128-255  256-511")
for design in ("full", "window"):
    r = long(design)
    prose = sum(r["prose"][64:]) / len(r["prose"][64:])
    bands = "  ".join(f"{x:7.3f}" for x in recall_by_back(r))
    print(f"  {design:8s} {prose:8.4f}    {bands}")
