"""The add kernel compiled for sm_80 at four tile sizes and three numbers of warps: the
layout TTGIR gives it, the elements each thread holds, and the SASS it becomes."""
import re

import common  # noqa: F401
from lowering import compile_add, no_loc, sass

for block, warps in ((128, 4), (1024, 1), (1024, 4), (1024, 8), (4096, 4)):
    k = compile_add(block, warps)
    layout = next(line for line in no_loc(k.asm["ttgir"]).splitlines()
                  if line.startswith("#blocked"))
    size = re.search(r"sizePerThread = \[(\d+)\]", layout).group(1)
    code = sass(k)
    loads = sum(" LDG" in f" {i}" for i in code)
    print(f"BLOCK {block:4d}, {warps} warps: sizePerThread {size}, {block // (32 * warps):3d}"
          f" elements a thread; SASS {len(code):4d} instructions, {loads:3d} LDG")
