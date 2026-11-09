import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exercises"))
from copy_task import accuracy  # noqa: E402

print("period k   source k - 1 back   window 4, N = 2: reach 6   full attention")
for k in (3, 5, 7, 8, 9, 12):
    print(f"{k:8d} {k - 1:19d} {accuracy(4, k):26.2f} {accuracy(None, k):16.2f}")
print("chance: 1 in 16 = 0.06")
