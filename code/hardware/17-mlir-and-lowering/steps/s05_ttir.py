"""The add kernel in TTIR, Triton's first MLIR dialect: one operation a line, every value a
tensor of 1,024 elements, the mask a tensor of i1. Source locations cut."""
from lowering import compile_add, no_loc

text = no_loc(compile_add().asm["ttir"])
body = text[text.index("tt.func"):]
for line in body.splitlines()[1:-2]:
    print(line.replace("!tt.ptr<f32>", "ptr").strip()[:92])
