import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "exercises"
sys.path.insert(0, str(HERE))
from harness import LONG, SEEDS, long  # noqa: E402
from project import DESIGNS  # noqa: E402

LIMIT = 1024  # MB of address space above the built model, set by memory.py on itself


def memory(design, L, batch=16):
    """One training step's growth in resident memory, or the failure, under LIMIT."""
    command = [sys.executable, str(HERE / "memory.py"), design, str(L), str(batch), str(LIMIT)]
    line = subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
    return "fails" if "failed" in line else line.split(": ")[1]


print(f"one training step of 16 documents, memory limit {LIMIT} MB above the model")
print("design   recall@512 (two seeds)  seconds a step   L=512    L=1024    L=2048")
for design in DESIGNS:
    runs = [long(design, s) for s in SEEDS]
    recall = " ".join(f"{r['recall']['512']:.3f}" for r in runs)
    seconds = sum(r["seconds"] for r in runs) / len(runs) / LONG["steps"]
    sizes = [memory(design, L) for L in (512, 1024, 2048)]
    print(f"{design:7s} {recall:>23s} {seconds:15.2f} " + " ".join(f"{s:>9s}" for s in sizes))
