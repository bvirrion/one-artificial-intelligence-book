"""The weekend problem: one load, six levels. For the add kernel (BLOCK 1024, 4 warps), the
operations that load x at each level, per element of the tile, and at which level the mask
stops being a tensor of i1 values and becomes a predicate."""
import re

import common  # noqa: F401
from lowering import compile_add, no_loc, sass

k = compile_add()
ttir, ttgir, llir = (no_loc(k.asm[s]) for s in ("ttir", "ttgir", "llir"))
ptx, code = k.asm["ptx"], sass(k)
threads = 32 * 4
rows = {"TTIR": (ttir.count("tt.load"), 1024), "TTGIR": (ttgir.count("tt.load"), 1024),
        "LLVM IR": (llir.count("ld.global"), 1024 // threads),
        "PTX": (sum("ld.global" in line for line in ptx.splitlines()), 1024 // threads),
        "SASS": (sum("LDG" in i for i in code), 1024 // threads)}
for level, (loads, elements) in rows.items():
    who = "the program" if elements == 1024 else "a thread"
    print(f"{level:7s}: {loads:2d} loads (x and y) for {elements:4d} elements of each, by"
          f" {who}: {loads / 2 / elements:.4f} a loaded element")
print("mask in TTIR:", re.search(r"%mask_\d+ = arith.cmpi[^\n]*", ttir).group(0).strip())
print("mask in LLVM IR:", re.search(r'"=r,l,b"\(ptr addrspace\(1\) %\d+, i1 %\d+\)', llir)
      .group(0))
print("mask in PTX:", " ".join(next(line for line in ptx.splitlines() if "setp" in line).split()))
print("mask in SASS:", next(i for i in code if "ISETP" in i))
