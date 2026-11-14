"""Audit the project chapters of this series' committed books as a stranger would meet them: take
a clean copy of the last commit (git archive HEAD, nothing uncommitted, no caches), and for each
project folder count what is there (README, steps, captured outputs, tests, seeds named, reference
tests) and run its tests, the reference ones deselected, one project at a time with a time limit.
Writes data/industry/record_audit.csv and record_runs.csv. Run once by hand (it takes a while);
nothing here is downloaded, and the copy is deleted at the end. With --static it rewrites only
record_audit.csv, without running a test, and only if HEAD is still the commit record_runs.csv ran.

A step is a numbered step file, sNN_*.py, .cpp, .rs or .sh: the first version counted every .py file in
steps/, which missed Book 10's C++, Rust and shell steps and counted two helper modules as steps."""
import csv
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data/industry"
LIMIT = 300                                   # seconds a project's tests may take
BOOKS = {"mathematics": 1, "classical-ml": 2, "deep-learning": 3, "reinforcement-learning": 4,
         "language-models": 5, "pretraining": 6, "distributed": 8, "post-training": 9, "inference": 10}
ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OPENBLAS_CORETYPE": "Haswell",
       "ATEN_CPU_CAPABILITY": "avx2", "ONEDNN_MAX_CPU_ISA": "AVX2"}
STEP = r"^s\d+_\w*\.(?:py|cpp|rs|sh)$"           # a numbered step file, in any of the four languages
SEED = r"seed"                                # a step names its seed: the word, not the practice
# An output names its machine when it states a library version, a thread setting or the processor's
# kernels. The first version (r"\bcpu\b|threads|machine|platform|...") matched simulated machines and a
# prompt; a library's name before a number matched timing tables, hence the three-part version.
MACHINE = (r"\b(?:python|numpy|torch|pytorch|scipy|scikit-learn|jax)\b[\"':=\s]+\d+\.\d+\.\d+"
           r"|\b\d+ thread\(s\)|\bthreads\b[\"':=\s]+\d+\b|_NUM_THREADS=\d"
           r"|\bAVX2\b|\bAVX-?512|cpu_capability|\bprocessor\b")


def clean_copy(dest):
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", "--format=tar", "HEAD"], capture_output=True,
                         check=True).stdout                   # the whole commit: tests read the chapters too
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    return head


def count(folder, pattern, sub):
    d = folder / sub
    return sum(1 for f in d.glob(pattern)) if d.is_dir() else 0


def step_files(folder):
    d = folder / "steps"
    return sorted(p for p in d.iterdir() if re.match(STEP, p.name)) if d.is_dir() else []


def static(folder):
    steps = step_files(folder)
    tests = sorted((folder / "tests").glob("test_*.py")) if (folder / "tests").is_dir() else []
    text = "\n".join(t.read_text(encoding="utf8", errors="replace") for t in tests)
    return {"readme": int(any(folder.glob("README*"))), "steps": len(steps),
            "steps_with_seed": sum(bool(re.search(SEED, s.read_text(encoding="utf8", errors="replace"), re.I))
                                   for s in steps),
            "outputs": count(folder, "*.txt", "outputs"),
            "outputs_naming_machine": sum(bool(re.search(MACHINE, o.read_text(encoding="utf8", errors="replace"), re.I))
                                          for o in (folder / "outputs").glob("*.txt"))
            if (folder / "outputs").is_dir() else 0,
            "test_files": len(tests), "test_functions": len(re.findall(r"^def test_", text, re.M)),
            "reference_tests": len(re.findall(r"@pytest\.mark\.reference", text)),
            "native_tests": count(folder, "*_test.cpp", "cpp") + int((folder / "Cargo.toml").exists())}


def run(copy, folder):
    env = {**os.environ, **ENV, "PYTHONPATH": str(copy / "code")}
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", "not reference",
                            str(folder / "tests")], cwd=copy, env=env, capture_output=True, text=True,
                           timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return {"status": "time limit", "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "deselected": 0,
                "minutes": f">{LIMIT // 60}"}
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
    n = {k: int(m.group(1)) if (m := re.search(rf"(\d+) {k}", last)) else 0
         for k in ("passed", "failed", "errors?", "skipped", "deselected")}
    status = {0: "passed", 1: "failed", 5: "nothing ran"}.get(p.returncode, f"exit {p.returncode}")
    return {"status": status, "passed": n["passed"], "failed": n["failed"], "errors": n["errors?"],
            "skipped": n["skipped"], "deselected": n["deselected"],
            "minutes": f"{max(1, round((time.monotonic() - t0) / 60))}"}


def main(static_only=False):
    with tempfile.TemporaryDirectory(prefix="record-audit-") as tmp:
        copy = Path(tmp)
        head = clean_copy(copy)
        if static_only:
            with (OUT / "record_runs.csv").open(encoding="utf8") as f:
                ran = {r["commit"] for r in csv.DictReader(f)}
            if ran != {head}:
                sys.exit(f"HEAD is {head}, the runs are of {ran}: run the whole audit")
        rows, runs = [], []
        for slug, book in BOOKS.items():
            for folder in sorted((copy / "code" / slug).glob("*-project-*")):
                rows.append({"book": book, "slug": slug, "chapter": folder.name, **static(folder), "ledger": "own"})
                if static_only:
                    continue
                r = run(copy, folder)
                runs.append({"book": book, "chapter": folder.name, "commit": head, **r, "ledger": "own"})
                print(f"{slug}/{folder.name}: {r['status']} {r['passed']}p {r['failed']}f {r['skipped']}s",
                      flush=True)
        for name, data in (("record_audit.csv", rows), ("record_runs.csv", runs))[:1 if static_only else 2]:
            with (OUT / name).open("w", encoding="utf8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                w.writeheader()
                w.writerows(data)
    print(f"{len(rows)} projects audited at commit {head}")


if __name__ == "__main__":
    main(static_only="--static" in sys.argv[1:])
