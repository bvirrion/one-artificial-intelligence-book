"""Reads s17's captured SASS of the vector add: the instructions by kind, and where the bounds
check is. It reads the output file, so it needs no nvcc."""
import collections
from pathlib import Path

text = (Path(__file__).resolve().parents[1] / "outputs" / "s17_ptx.txt").read_text()
sass = text.split("== SASS of saxpy\n")[1].splitlines()
words = [line.split()[1:] for line in sass]
ops = collections.Counter((w[1] if w[0].startswith("@") else w[0]).split(".")[0].rstrip(";")
                          for w in words)
print("instructions:", len(sass))
print("by kind:", ", ".join(f"{k} {v}" for k, v in sorted(ops.items())))
for line in sass:
    if "ISETP" in line or "@P0" in line:
        print("bounds check:", line)
