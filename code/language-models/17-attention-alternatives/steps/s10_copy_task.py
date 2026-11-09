import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from copy_mixers import BACK, table  # noqa: E402

result = table()
print("places back" + "".join(f"{b:7d}" for b in BACK))
for kind, row in result.items():
    print(f"{kind:11s}" + "".join(f"{row[str(b)]:7.2f}" for b in BACK))
print("chance: 1 in 16 = 0.06")
