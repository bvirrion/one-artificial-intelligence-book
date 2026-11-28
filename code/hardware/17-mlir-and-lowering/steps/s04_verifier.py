"""A StableHLO module written by hand with one mistake: an add of a
4-vector and a 5-vector. Parsing runs MLIR's verifier on every operation, and the
module is refused."""
import textwrap

from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir

BAD = """
func.func @f(%x: tensor<4xf32>, %y: tensor<5xf32>) -> tensor<4xf32> {
  %0 = stablehlo.add %x, %y : (tensor<4xf32>, tensor<5xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
"""

with jax_mlir.make_ir_context():
    try:
        ir.Module.parse(BAD)
    except Exception as err:                     # jaxlib's MLIRError
        print(type(err).__name__)
        for line in str(err).splitlines():
            print(textwrap.fill(line.strip(), 84, initial_indent="  ",
                                subsequent_indent="      "))
