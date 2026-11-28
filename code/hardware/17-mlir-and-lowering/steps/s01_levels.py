"""Chapter 10's add kernel at every level Triton and the CUDA tools take it through, compiled
for sm_80 and never run: Python, Triton's IR (TTIR), Triton's GPU IR (TTGIR), LLVM IR, PTX
and SASS. Each level's size, and the line that loads x at each."""
import inspect

from lowering import compile_add, no_loc, sass
from s01_add import add_kernel

k = compile_add()
levels = {"Python": inspect.getsource(add_kernel.fn), "TTIR": no_loc(k.asm["ttir"]),
          "TTGIR": no_loc(k.asm["ttgir"]), "LLVM IR": no_loc(k.asm["llir"]),
          "PTX": k.asm["ptx"], "SASS": "\n".join(sass(k))}
marks = {"Python": "tl.load(x_ptr", "TTIR": "tt.load", "TTGIR": "tt.load",
         "LLVM IR": "ld.global", "PTX": "ld.global", "SASS": "LDG"}
for name, text in levels.items():
    lines = [line for line in text.splitlines() if line.strip()]
    first = next(line.strip() for line in lines if marks[name] in line)
    print(f"{name:7s} {len(lines):4d} lines; first load: {first[:62]}")
