"""Which algebraic identities MLIR's canonicalize applies to floats: x * 1.0, x * 0.0, x - x,
x + (-0.0), x / 1.0, and the same identities on integers, each in a function of its own."""
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir, passmanager

CASES = {"x * 1.0": ("f32", "mulf", "1.0"), "x * 0.0": ("f32", "mulf", "0.0"),
         "x + -0.0": ("f32", "addf", "-0.0"), "x + 0.0": ("f32", "addf", "0.0"),
         "x / 1.0": ("f32", "divf", "1.0"), "x - x": ("f32", "subf", None),
         "i * 0": ("i32", "muli", "0"), "i - i": ("i32", "subi", None)}
with jax_mlir.make_ir_context():
    for name, (ty, op, const) in CASES.items():
        if const is None:
            body = f"%r = arith.{op} %x, %x : {ty}"
        else:
            body = f"%c = arith.constant {const} : {ty}\n  %r = arith.{op} %x, %c : {ty}"
        module = ir.Module.parse(f"func.func @f(%x: {ty}) -> {ty} {{\n  {body}\n"
                                 f"  return %r : {ty}\n}}")
        passmanager.PassManager.parse("builtin.module(func.func(canonicalize))").run(
            module.operation)
        ret = str(module).split("return ")[1].split(" :")[0]
        verdict = "folded" if f"arith.{op}" not in str(module) else "kept"
        print(f"{name:9s}: {verdict:6s} (returns {ret})")
