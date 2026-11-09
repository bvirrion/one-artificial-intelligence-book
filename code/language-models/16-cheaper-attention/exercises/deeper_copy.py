"""Exercise 8: the copy task with a window of 4 and three blocks: does the reach N (w - 1) = 9 show?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from copy_task import accuracy  # noqa: E402

print("period k   source k - 1 back   window 4, N = 2   window 4, N = 3")
for k in (7, 8, 10, 11, 12):
    print(f"{k:8d} {k - 1:19d} {accuracy(4, k):17.2f} {accuracy(4, k, layers=3):17.2f}")
