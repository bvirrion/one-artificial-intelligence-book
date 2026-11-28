"""MLIR's own passes run through a PassManager. First on StableHLO from JAX, a function with a
repeated product: canonicalize, then cse. Then on a function written by hand in the arith
dialect, where canonicalize has folding patterns to apply."""
import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir, passmanager

ARITH = """
func.func @g(%x: f32) -> f32 {
  %c2 = arith.constant 2.0 : f32
  %c3 = arith.constant 3.0 : f32
  %six = arith.mulf %c2, %c3 : f32
  %a = arith.addf %x, %six : f32
  %zero = arith.constant 0.0 : f32
  %b = arith.addf %a, %zero : f32
  %minus_zero = arith.constant -0.0 : f32
  %c = arith.addf %b, %minus_zero : f32
  %unused = arith.mulf %x, %x : f32
  return %c : f32
}"""


def f(x):
    return x * 2.0 + x * 2.0                     # the same product twice


def count(module):
    """Operations in the module's one function, its return included."""
    return len(module.body.operations[0].regions[0].blocks[0].operations)


def run(module, pipeline):
    before = count(module)
    passmanager.PassManager.parse(f"builtin.module(func.func({pipeline}))").run(
        module.operation)
    print(f"  {pipeline:12s}: {before} -> {count(module)} operations")


with jax_mlir.make_ir_context():
    print("StableHLO from JAX:")
    module = ir.Module.parse(jax.jit(f).lower(jnp.ones(8)).as_text())
    for pipeline in ("canonicalize", "cse"):
        run(module, pipeline)
    print("arith, by hand:")
    module = ir.Module.parse(ARITH)
    run(module, "canonicalize")
    body = str(module).split("{", 2)[2].rsplit("}", 2)[0]
    print("\n".join(line.rstrip() for line in body.splitlines() if line.strip()))
