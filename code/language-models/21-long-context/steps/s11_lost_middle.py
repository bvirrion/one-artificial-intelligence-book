import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from harness import DEPTHS, long  # noqa: E402
from longctx import DESIGNS  # noqa: E402

print("recall of 100 needles at each depth: 0 the start, 1 just before the question")
print("  depth      " + " ".join(f"{d:4.1f}" for d in DEPTHS))
for design in DESIGNS:
    print(f"  {design:10s} " + " ".join(f"{x:4.2f}" for x in long(design)["depth"]))
