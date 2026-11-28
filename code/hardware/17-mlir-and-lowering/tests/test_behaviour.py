"""What chapter 17's steps claim that holds with this Triton (3.8) and this jaxlib on any CPU:
the add kernel's levels, its layout, the transpose's layout conversion, the verifier's
refusal, canonicalize's float rules, and XLA's vector types appearing only after LLVM."""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from lowering import compile_add, no_loc, sass  # noqa: E402  (before triton)


@pytest.fixture(scope="module")
def add():
    return compile_add()


def test_levels(add):
    assert set(add.asm) >= {"ttir", "ttgir", "llir", "ptx", "cubin"}
    assert "tt.load" in add.asm["ttir"] and "#ttg.blocked" in add.asm["ttgir"]
    assert "sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [4]" in add.asm["ttgir"]
    code = sass(add)
    assert sum("LDG" in i for i in code) == 16 and all(i.startswith("@") for i in code
                                                        if "LDG" in i)
    assert "loc(" not in no_loc(add.asm["ttir"])


def test_layout_conversion():
    from lowering import compile_for_a100
    from s07_layout_conversion import SIGNATURE, copy_kernel, transpose_kernel
    copy = compile_for_a100(copy_kernel, SIGNATURE, {"B": 64}, num_warps=4)
    trans = compile_for_a100(transpose_kernel, SIGNATURE, {"B": 64}, num_warps=4)
    assert "convert_layout" not in copy.asm["ttgir"] and copy.metadata.shared == 0
    assert trans.asm["ttgir"].count("ttg.convert_layout") == 1 and trans.metadata.shared == 16384


def test_mlir_bindings():
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib.mlir import ir, passmanager
    from s04_verifier import BAD
    with jax_mlir.make_ir_context():
        with pytest.raises(Exception, match="requires the same shape"):
            ir.Module.parse(BAD)
        module = ir.Module.parse("func.func @f(%x: f32) -> f32 {\n  %c = arith.constant 0.0 : f32\n"
                                 "  %r = arith.addf %x, %c : f32\n  return %r : f32\n}")
        passmanager.PassManager.parse("builtin.module(func.func(canonicalize))").run(
            module.operation)
        assert "arith.addf" in str(module)          # x + 0.0 is not x when x is -0.0


def test_xla_vectorises_after_llvm():
    import subprocess
    out = subprocess.run([sys.executable, "steps/s10_xla_cpu.py"], capture_output=True, text=True,
                         check=True, cwd=Path(__file__).resolve().parents[1],
                         env=dict(os.environ, JAX_PLATFORMS="cpu"),
                         preexec_fn=lambda: os.sched_setaffinity(0, {0})).stdout   # one core, as captured
    assert "ir-no-opt  : 119 lines; vector types none" in out
    assert "'8': 44" in out
