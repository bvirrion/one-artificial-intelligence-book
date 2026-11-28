"""The add kernel compiled twice: as before, and told that its pointers and n are multiples
of 16, as Triton's launcher tells it when the tensors are aligned. The layout, the PTX
loads and the SASS of each."""
import common  # noqa: F401
from lowering import A100, ADD, compile_add, no_loc, sass  # first: compile, never interpret

# isort: split
import triton
from s01_add import add_kernel

HINT = [["tt.divisibility", 16]]
source = triton.compiler.ASTSource(fn=add_kernel, signature=ADD, constexprs={"BLOCK": 1024},
                                   attrs={(i,): HINT for i in range(4)})
for name, k in (("no hints", compile_add()),
                ("aligned", triton.compile(source, target=A100, options={"num_warps": 4}))):
    layout = next(line for line in no_loc(k.asm["ttgir"]).splitlines()
                  if line.startswith("#blocked"))
    ptx, code = k.asm["ptx"], sass(k)
    print(f"{name:8s}: {layout.split('<{')[1].split(', threadsPerWarp')[0]};"
          f" PTX {ptx.count('ld.global.v4')} ld.global.v4 of {ptx.count('ld.global')} loads;"
          f" SASS {len(code)} instructions")
    print(f"          first load: {next(i for i in code if 'LDG' in i)}")
