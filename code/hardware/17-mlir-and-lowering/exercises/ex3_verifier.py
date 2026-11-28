"""Three more modules with one mistake each: a use of a value never defined, a function
whose body does not end with a return, and an arith add of two floats with the integer
operation. MLIR's verifier names each mistake."""
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir

BROKEN = {
    "undefined value": """
func.func @f(%x: f32) -> f32 {
  %0 = arith.addf %x, %y : f32
  return %0 : f32
}""",
    "no terminator": """
func.func @f(%x: f32) -> f32 {
  %0 = arith.addf %x, %x : f32
}""",
    "integer add on floats": """
func.func @f(%x: f32) -> f32 {
  %0 = arith.addi %x, %x : f32
  return %0 : f32
}""",
}
with jax_mlir.make_ir_context():
    for name, text in BROKEN.items():
        try:
            ir.Module.parse(text)
            print(f"{name}: accepted")
        except Exception as err:
            message = next(line for line in str(err).splitlines() if "error:" in line)
            print(f"{name}:\n    {message.split('error: ')[1][:88]}")
