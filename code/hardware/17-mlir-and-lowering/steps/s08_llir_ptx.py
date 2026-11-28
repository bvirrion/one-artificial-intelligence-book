"""One load of x followed down two more levels: in LLVM IR, where Triton has written it as
inline PTX with its mask as an i1 operand, and in PTX, where the mask is a predicate
register that guards the instruction."""
import re
import textwrap

from lowering import compile_add, no_loc

k = compile_add()
llir = no_loc(k.asm["llir"])
loads = [line.strip() for line in llir.splitlines() if "ld.global" in line]
print(f"LLVM IR: {len(loads)} inline-asm loads; the first:")
print(textwrap.fill(re.sub(r"\s+", " ", loads[0]), 84, initial_indent="  ",
                    subsequent_indent="      "))
ptx = k.asm["ptx"].splitlines()
for i, line in enumerate(ptx):
    if "ld.global" in line:
        print("PTX, the first load and the lines that make its predicate:")
        pred = re.search(r"@(%p\d+)", line).group(1)
        setp = next(p for p in reversed(ptx[:i]) if "setp" in p and pred in p)
        print("  " + " ".join(setp.split()))
        print("  " + " ".join(line.split()))
        break
print(f"PTX: {sum('ld.global' in line for line in ptx)} ld.global,"
      f" {sum('st.global' in line for line in ptx)} st.global,"
      f" {sum('add.f32' in line for line in ptx)} add.f32 in {len(ptx)} lines")
