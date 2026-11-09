"""Long runs, once: Book 5's base model and any later run whose result chapters load instead of recompute.

A run is a command that writes its results with atomic_save and atomic_json. cached_run takes a lock, runs the command
in a pinned subprocess with its output in a log file, and returns. So the results do not depend on the caller's thread
count or kernels, a second caller waits, a killed run leaves no half file, and nothing reaches the caller's stdout or
stderr, which tools/capture_output.py would print. A call with the results already there does nothing at all.
"""
import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
# The same pins as tools/capture_output.py: other kernels sum in another order, and the digits move.
PINNED = {
    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    "OPENBLAS_CORETYPE": "Haswell", "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2",
    "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_KNL AVX512_KNM AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL",
    "PYTHONHASHSEED": "0", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", "JAX_PLATFORMS": "cpu",
}


def cache_dir() -> Path:
    """.lab-cache at the root of the repository, or $LAB_CACHE."""
    return Path(os.environ.get("LAB_CACHE", ROOT / ".lab-cache"))


def fingerprint(*parts) -> str:
    """Twelve hex digits over files (their bytes), and anything else (its repr)."""
    h = hashlib.sha256()
    for part in parts:
        h.update(part.read_bytes() if isinstance(part, Path) else repr(part).encode())
    return h.hexdigest()[:12]


def _replace_atomically(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)  # a fresh checkout (CI) has no .lab-cache yet
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    write(tmp)
    os.replace(tmp, path)


def atomic_save(obj, path: Path) -> None:
    """torch.save through a temporary file and a rename: readers see all of the file or none of it."""
    _replace_atomically(path, lambda tmp: torch.save(obj, tmp))


def atomic_json(obj, path: Path) -> None:
    _replace_atomically(path, lambda tmp: tmp.write_text(json.dumps(obj, indent=1), encoding="utf8"))


def cached_run(stem: str, command: list[str], outputs: tuple[str, ...] = (".pt", ".json"), cwd: Path = ROOT) -> Path:
    """Run command unless every <stem><suffix> exists in cache_dir(). Return the directory.

    The child inherits the lock, so if the caller is killed a waiting process still waits for the run to end. A failed
    run raises RuntimeError with the end of its log.
    """
    cache = cache_dir()

    def done():
        return all((cache / f"{stem}{s}").exists() for s in outputs)

    if done():
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    with open(cache / f"{stem}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if done():
            return cache
        log = cache / f"{stem}.log"
        with open(log, "w") as out:
            result = subprocess.run(command, cwd=cwd, env={**os.environ, **PINNED}, stdout=out,
                                    stderr=subprocess.STDOUT, preexec_fn=lambda: os.nice(19),
                                    pass_fds=(lock.fileno(),))
        if result.returncode != 0 or not done():
            tail = log.read_text(encoding="utf8")[-2000:]
            raise RuntimeError(f"{stem}: exit {result.returncode}, results incomplete. End of {log}:\n{tail}")
    return cache
