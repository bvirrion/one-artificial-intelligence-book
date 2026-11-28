"""Compiling Triton kernels for an A100-class GPU (compute capability 8.0) on a machine with no
GPU. Import this before triton: it turns the interpreter off for this process and gives the
compiler a fresh cache directory, so every run compiles from scratch."""
import atexit
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

os.environ["TRITON_INTERPRET"] = "0"            # compile, do not interpret
CACHE = tempfile.mkdtemp(prefix="triton-cache-")
os.environ["TRITON_CACHE_DIR"] = CACHE
atexit.register(shutil.rmtree, CACHE, ignore_errors=True)

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402

A100 = GPUTarget("cuda", 80, 32)                # backend, compute capability, warp size
CUOBJDUMP = Path(triton.__file__).parent / "backends" / "nvidia" / "bin" / "cuobjdump"


def compile_for_a100(fn, signature, constants, **options):
    """triton.compile for sm_80: every stage of the pipeline, kept in kernel.asm."""
    source = triton.compiler.ASTSource(fn=fn, signature=signature, constexprs=constants)
    return triton.compile(source, target=A100, options=options)


def resources(kernel):
    """Registers, shared and local memory per thread or block, read from the cubin."""
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "kernel.cubin"
        cubin.write_bytes(kernel.asm["cubin"])
        out = subprocess.run([str(CUOBJDUMP), "--dump-resource-usage", str(cubin)],
                             capture_output=True, text=True, check=True).stdout
    line = next(x for x in out.splitlines() if "REG:" in x)
    return {k: int(v) for k, v in (f.split(":") for f in line.split() if f.split(":")[0]
                                   in ("REG", "SHARED", "LOCAL", "STACK"))}
