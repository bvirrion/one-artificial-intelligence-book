"""What chapter 17's steps share: chapter 10's add kernel compiled by Triton for an A100-class
GPU (sm_80) with no GPU present, its SASS read with the cuobjdump that ships with Triton, and
MLIR text printed without the source locations attached to every operation."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "10-triton" / "steps"))
from compiled import A100, CUOBJDUMP, compile_for_a100  # noqa: E402,F401  (before triton)
from s01_add import add_kernel  # noqa: E402

ADD = {"x_ptr": "*fp32", "y_ptr": "*fp32", "z_ptr": "*fp32", "n": "i32", "BLOCK": "constexpr"}


def compile_add(block=1024, warps=4):
    """Chapter 10's add kernel for sm_80: every stage in kernel.asm."""
    return compile_for_a100(add_kernel, ADD, {"BLOCK": block}, num_warps=warps)


def no_loc(text):
    """MLIR or LLVM text without source locations and debug metadata."""
    text = re.sub(r" loc\((?:[^()]|\([^()]*\))*\)", "", text)
    lines = [line for line in text.splitlines()
             if not re.match(r"\s*(#loc|!\d|!llvm\.|attributes #|source_filename)", line)]
    return "\n".join(re.sub(r", !dbg !\d+", "", line) for line in lines)


def sass(kernel):
    """The SASS of a compiled kernel: one instruction a line, addresses and encodings cut."""
    with tempfile.TemporaryDirectory() as tmp:
        cubin = Path(tmp) / "kernel.cubin"
        cubin.write_bytes(kernel.asm["cubin"])
        out = subprocess.run([str(CUOBJDUMP), "-sass", str(cubin)],
                             capture_output=True, text=True, check=True).stdout
    found = re.findall(r"^\s+/\*[0-9a-f]{4}\*/\s+(.*?)\s*;", out, flags=re.M)
    return [i for i in found if not i.startswith("NOP")]
