"""Write chart data: skip-gram's score against PMI - ln k, for 400 frequent pairs. Reads the vectors step s07 saved."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    script = str(HERE / "exercises" / "implicit_matrix.py")
    subprocess.run([sys.executable, script, str(OUT / "implicit.csv")], check=True)
