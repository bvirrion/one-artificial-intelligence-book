#!/usr/bin/env python3
"""Run steps and write what they print: the ONLY writer of code/<slug>/<chapter>/outputs/*.txt.

    tools/capture_output.py code/language-models/07-causal-self-attention            # every step
    tools/capture_output.py code/language-models/07-causal-self-attention s03 s04    # those steps
    tools/capture_output.py code/inference/01-anatomy-of-a-request --measured        # only its measured steps

The first line of the file is the command, then stdout and stderr merged, as a reader would see them.
The chapter directory and the virtual environment are replaced in paths, so a traceback does not depend
on where the repository is checked out. tools/check_outputs.py reuses run_step() and compares bytes.

A step is one file: sNN_name.py, .sh, .cpp (g++ -std=c++20 -O2 -Wall -Wextra), .rs (rustc --edition 2021 -O)
or .cu (Book 7). A .cu step is compiled and NOT run: the machine that writes the book has the CUDA toolkit and no GPU.
Its output is what nvcc prints with --resource-usage (registers and shared memory per kernel), or the compile error.
A compiler's error is the step's output, so a staged compile failure can be printed. A project with several files
or crates is driven from a .sh step.

steps/MEASURED.txt lists the steps that print timings, one stem per line. tools/check_outputs.py checks their
structure and not their digits (mask()), and they are recaptured on a quiet machine with --measured.
A stem followed by the word `verdicts` also prints verdicts read from those timings at the edge of a noise floor
(`higher`, `lower`, `no difference shown`, the metrics within a margin), which flip between two runs on the same
idle machine; check_outputs masks them too (mask_verdicts()). Its decision lines stay checked.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINNED = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell", "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2",
    "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL",
    "PYTHONHASHSEED": "0", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "JAX_PLATFORMS": "cpu",
    "TRITON_INTERPRET": "1",  # Book 7: Triton kernels run on the CPU through its interpreter (no GPU)
    "TORCHINDUCTOR_COMPILE_THREADS": "1",  # Book 7: torch.compile's default is one compile worker per core
}
TIMEOUT = 900
# A step that runs away (a staged hang that was not bounded reached 16.5 GB on a 20 GB laptop) dies here, not in the machine.
# No swap, so that it is killed at once and doesn't push the user's programs out of memory first.
CAP = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=4G", "-p", "MemorySwapMax=0"]


STEP_SUFFIXES = (".py", ".sh", ".cpp", ".rs", ".cu")
# Book 7: nvcc is found on PATH or in the toolkit's default place. Without it a .cu step is not rerun (CI).
NVCC = shutil.which("nvcc") or next((p for p in ["/usr/local/cuda/bin/nvcc"] if Path(p).exists()), None)
NVCC_FLAGS = ["-arch=sm_80", "-std=c++20", "-O2", "--resource-usage"]


def missing_tools(step: Path) -> list[str]:
    """The tools a step needs that this machine lacks (CI has no nvcc, iverilog or verilator).

    A .cu step needs nvcc. A .sh step names what it needs in a comment line near its top: `# needs: nvcc iverilog`.
    check_outputs.py does not rerun such a step where a tool is missing; tests skip themselves the same way."""
    need = ["nvcc"] if step.suffix == ".cu" else []
    if step.suffix == ".sh":
        for line in step.read_text(encoding="utf8").splitlines()[:10]:
            m = re.match(r"#\s*needs:\s*(.+)", line)
            if m:
                need += m.group(1).split()
    return [t for t in need if (NVCC is None if t == "nvcc" else shutil.which(t) is None)]


def find_steps(chapter: Path) -> list[Path]:
    """Every step file of a chapter, in order."""
    return sorted(p for p in (chapter / "steps").glob("s[0-9]*.*") if p.suffix in STEP_SUFFIXES)


def find_step(chapter: Path, stem: str) -> Path | None:
    return next((p for p in find_steps(chapter) if p.stem == stem), None)


def _measured(chapter: Path) -> list[list[str]]:
    f = chapter / "steps" / "MEASURED.txt"
    if not f.exists():
        return []
    lines = (line.split("#")[0].split() for line in f.read_text(encoding="utf8").splitlines())
    return [words for words in lines if words]


def measured_stems(chapter: Path) -> set[str]:
    """The steps that print timings (steps/MEASURED.txt)."""
    return {Path(words[0]).stem for words in _measured(chapter)}


def verdict_stems(chapter: Path) -> set[str]:
    """The measured steps whose verdicts sit at the edge of a noise floor (marked `verdicts` in MEASURED.txt)."""
    return {Path(words[0]).stem for words in _measured(chapter) if "verdicts" in words[1:]}


def mask(text: str) -> str:
    """A measured output without its digits or its column widths: what must stay the same from one run to another."""
    text = re.sub(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?", "#", text)
    return re.sub(r"[ \t]+", " ", text)


def mask_verdicts(text: str) -> str:
    """A masked output without the verdicts its timings decide: what two idle runs of a borderline comparison share."""
    text = re.sub(r"\b(no difference shown|higher|lower)\b", "V", text)
    text = re.sub(r"(within #%:).*", r"\1 ...", text)
    return re.sub(r"\[ ", "[", text)


def _run(cmd, chapter: Path, env: dict, timeout: int = TIMEOUT, one_core: bool = False) -> subprocess.CompletedProcess:
    def pin():
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[os.getpid() % len(cores)]})

    capped = CAP + cmd if shutil.which("systemd-run") and "XDG_RUNTIME_DIR" in os.environ else cmd  # CI has no user manager
    return subprocess.run(capped, cwd=chapter, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          timeout=timeout, preexec_fn=pin if one_core else None)


def run_step(chapter: Path, step: Path) -> str:
    """Return the file contents a capture of this step should have."""
    rel = step.relative_to(chapter)
    env = {**os.environ, **PINNED}
    if step.suffix == ".py":
        # JAX ignores every thread setting (68 threads under OMP_NUM_THREADS=1): only an affinity holds it to one core,
        # and it goes here so that no listing has to carry that line.
        one_core = "jax" in step.read_text(encoding="utf8")
        command = f"python {rel}"
        text = _run([str(ROOT / ".venv/bin/python"), str(rel)], chapter, env, one_core=one_core).stdout
    elif step.suffix == ".sh":
        env["PATH"] = f"{ROOT / '.venv/bin'}{os.pathsep}{env['PATH']}"  # `python` in a shell step is the pinned one
        command, text = f"bash {rel}", _run(["bash", str(rel)], chapter, env).stdout
    elif step.suffix == ".cu":
        if NVCC is None:
            raise RuntimeError(f"{step}: no nvcc on this machine, a .cu step cannot be captured")
        with tempfile.TemporaryDirectory(prefix="oai-step-") as tmp:
            obj = Path(tmp) / f"{step.stem}.o"
            command = f"nvcc {' '.join(NVCC_FLAGS)} -c -o {step.stem}.o {rel}"
            text = _run([NVCC, *NVCC_FLAGS, "-c", "-o", str(obj), str(rel)], chapter, {**env, "LC_ALL": "C"}).stdout
            text = text.replace(str(obj), f"{step.stem}.o").replace(tmp + "/", "")
            # ptxas's own compile time changes from run to run; it is the one line not kept.
            text = re.sub(r"(?m)^ptxas info\s*: Compile time = .*\n", "", text)
    else:
        with tempfile.TemporaryDirectory(prefix="oai-step-") as tmp:
            exe = Path(tmp) / step.stem
            if step.suffix == ".cpp":
                build = ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-o", str(exe), str(rel)]
                command = f"g++ -std=c++20 -O2 -Wall -Wextra -o {step.stem} {rel} && ./{step.stem}"
            else:
                build = ["rustc", "--edition", "2021", "-O", "-o", str(exe), str(rel)]
                command = f"rustc --edition 2021 -O -o {step.stem} {rel} && ./{step.stem}"
            built = _run(build, chapter, {**env, "LC_ALL": "C"})  # plain ASCII quotes in compiler errors
            text = built.stdout
            if built.returncode == 0:
                text += _run([str(exe)], chapter, env).stdout
            text = text.replace(str(exe), f"./{step.stem}")
    text = text.replace(str(chapter.resolve()) + "/", "")
    # Book 7: torch's Kineto profiler writes `USDT:<timestamp> <pid> ... profiler_start/stop` on stderr, and no
    # setting silences it. Those lines change on every run and say nothing to a reader.
    text = re.sub(r"(?m)^USDT:.*\n?", "", text)
    text = re.sub(r"[^\s\"]*/site-packages/", "site-packages/", text)
    text = text.replace(str(ROOT) + "/", "")
    return f"$ {command}\n{text}"


def output_path(chapter: Path, step: Path) -> Path:
    return chapter / "outputs" / (step.stem + ".txt")


def main() -> int:
    chapter = (ROOT / sys.argv[1]).resolve()
    wanted = sys.argv[2:]
    steps = find_steps(chapter)
    if "--measured" in wanted:
        stems = measured_stems(chapter)
        steps = [s for s in steps if s.stem in stems]
    elif wanted:
        steps = [s for s in steps if any(s.stem.startswith(w) for w in wanted)]
    (chapter / "outputs").mkdir(exist_ok=True)
    for step in steps:
        out = run_step(chapter, step)
        output_path(chapter, step).write_text(out, encoding="utf8")
        print(f"captured {step.name}: {len(out.splitlines())} lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
