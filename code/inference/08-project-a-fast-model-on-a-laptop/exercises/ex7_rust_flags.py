"""Exercise 8.7: the Rust model of s11 under other flags. Rust has no -ffast-math; its eight sums are written in the
source, so what is left for the compiler to do?"""
import os
import subprocess

from common import CHAPTER
from lab.export import engine_dir

exe = engine_dir() / "ex7_forward"
for flags in (["-O"], ["-C", "opt-level=3"], ["-C", "opt-level=3", "-C", "target-cpu=haswell"]):
    subprocess.run(["rustc", "--edition", "2021", *flags, "-o", str(exe), "steps/s11_forward.rs"], check=True,
                   cwd=CHAPTER)
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True, cwd=CHAPTER,
                         env=os.environ).stdout.splitlines()
    print(f"{' '.join(flags):40} {out[-1]:20} {out[0].split(':')[1].strip()}")
