"""Which dialects each of Triton's MLIR levels uses, and how often: the operations of the add
kernel's TTIR and TTGIR counted by dialect prefix, then the LLVM IR's instructions."""
import collections
import re

import common  # noqa: F401
from lowering import compile_add, no_loc

k = compile_add()
for level in ("ttir", "ttgir"):
    ops = re.findall(r"(?:= |^\s*)([a-z_]+)\.([a-z_]+)", no_loc(k.asm[level]), flags=re.M)
    by = collections.Counter(d for d, _ in ops if d in ("tt", "ttg", "arith", "scf", "gpu"))
    print(f"{level:5s}: {dict(sorted(by.items()))}")
body = no_loc(k.asm["llir"])
insts = collections.Counter(re.findall(r"^\s+(?:%\S+ = )?(?:tail )?([a-z]+)\b", body, flags=re.M))
print("llir :", ", ".join(f"{name} {n}" for name, n in insts.most_common(8)))
