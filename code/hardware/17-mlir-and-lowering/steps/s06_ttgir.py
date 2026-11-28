"""The same kernel in TTGIR: every tensor now carries a layout, which says which thread of
which warp holds which element. The layout read, and the owner of chosen elements computed."""
import re

from lowering import compile_add, no_loc

text = no_loc(compile_add().asm["ttgir"])
layout = next(line for line in text.splitlines() if line.startswith("#blocked"))
print(layout.replace(", threadsPerWarp", ",\n    threadsPerWarp"))
module = re.search(r"module attributes \{(.*)\}", text).group(1)
print("module:", ", ".join(a for a in module.split(", ") if "warps" in a or "target" in a))
size = int(re.search(r"sizePerThread = \[(\d+)\]", layout).group(1))
lanes = int(re.search(r"threadsPerWarp = \[(\d+)\]", layout).group(1))
warps = int(re.search(r"warpsPerCTA = \[(\d+)\]", layout).group(1))
per_pass = size * lanes * warps                  # elements the block covers in one pass
print(f"{size} x {lanes} x {warps} = {per_pass} elements a pass; 1024 elements:"
      f" {1024 // per_pass} passes, {1024 // (lanes * warps)} registers a thread")
for e in (0, 1, 31, 32, 127, 128, 1023):
    thread = (e % per_pass) // size
    print(f"  element {e:4d}: warp {thread // lanes}, lane {thread % lanes:2d},"
          f" register {e // per_pass * size + e % size}")
