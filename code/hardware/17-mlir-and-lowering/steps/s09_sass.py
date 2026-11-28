"""The SASS of the add kernel, read from the cubin with cuobjdump: the instructions an sm_80
GPU would run. Counted by kind; then the first three loads, adds and stores, and every
instruction that is not predicated or that changes the flow of control."""
import collections
import textwrap

from lowering import compile_add, sass


def opcode(instruction):
    words = instruction.split()
    return (words[1] if words[0].startswith("@") else words[0]).split(".")[0]


code = sass(compile_add())
kinds = collections.Counter(opcode(i) for i in code)
print(f"{len(code)} instructions:")
print(textwrap.fill(", ".join(f"{k} {n}" for k, n in kinds.most_common()), 84,
                    initial_indent="  ", subsequent_indent="  "))
for kind in ("LDG", "FADD", "STG"):
    found = [i for i in code if opcode(i) == kind]
    predicated = sum(i.startswith("@") for i in found)
    print(f"{kind}: {len(found)}, {predicated} predicated; first three:")
    for i in found[:3]:
        print("    " + " ".join(i.split()))
print("control flow:", "; ".join(" ".join(i.split()) for i in code
                                  if opcode(i) in ("BRA", "EXIT")))
