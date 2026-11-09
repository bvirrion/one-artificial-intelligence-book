import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import nar  # noqa: E402

r = nar()  # 2,000 steps, each window's continuation masked at its own rate in (0, 1]
print("step   training loss   accuracy on 128 validation windows, continuation masked at")
print("                              10 %      50 %     100 %")
for step, loss, *acc in r["curve"]:
    print(f"{step:4d}   {loss:13.3f}   " + "  ".join(f"{a:8.3f}" for a in acc))
print(f"laptop {r['seconds'] / 60:.0f} minutes")
