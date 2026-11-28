"""The numbers chapter 10's solutions quote, from the exercise scripts: interpreted, counted or
compiled (Triton's bundled compiler, no GPU), so exact on this toolchain."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/10-triton.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
ENV = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, env=ENV,
                         capture_output=True, text=True, check=True).stdout
    return " ".join(out.split())


def test_tiles_and_widths():
    ex1 = run("ex1_blocks")
    assert ex1.count("24 masked lanes") == 5 and ex1.count("True") == 5
    ex2 = run("ex2_widths")
    for part in ("tile 8, 12.5% masked", "tile 1024, 2.3% masked", "tile 2048, 50.0% masked"):
        assert part in ex2
    assert "12.5, 2.3, 0 and 50" in SOL


def test_threshold_and_padding():
    ex3 = run("ex3_threshold")
    assert "x = 88.722832, first overflow at 88.722839" in ex3 and "= 88.722839" in ex3
    assert "88.722832" in SOL
    ex4 = run("ex4_padding")
    for done, pad in (("614400", "10.0%"), ("737280", "25.0%"), ("1572864", "64.8%"),
                      ("2097152", "73.6%")):
        assert f"{done} multiply-adds for 552960, padding {pad}" in ex4
    assert ex4.count("correct: True") == 4 and "2,097,152 (73.6" in SOL


def test_groups():
    ex5 = run("ex5_groups")
    for g, p in ((1, 18), (2, 18), (4, 12), (8, 12), (16, 18)):
        assert f"wave 32, group {g}: {p} panels" in ex5
    assert all(f"wave 128, group {g}: 24 panels" in ex5 for g in (1, 2, 4, 8, 16))


def test_compiled_add():
    ex6 = run("ex6_compiled_add")
    for block, regs, per in ((128, 12, 1), (256, 16, 2), (1024, 28, 8), (4096, 96, 32)):
        assert f"tile {block}: {regs} registers, 0 B local, {per} elements" in ex6
    assert "12, 16, 28 and 96 registers" in SOL


def test_accumulators_and_online():
    ex7 = run("ex7_f16_accumulate")
    for part in ("K 32, float32 accumulator: relative error 7.2e-08",
                 "K 32, float16 accumulator: relative error 3.0e-04",
                 "K 2048, float32 accumulator: relative error 2.2e-07",
                 "K 2048, float16 accumulator: relative error 1.7e-03"):
        assert part in ex7
    ex8 = run("ex8_online_softmax")
    assert "tiles per row: 12" in ex8 and "4.7e-10" in ex8 and "nan: False" in ex8


def test_problem():
    pb = run("pb_shapes")
    for shape, n in (("(1, 1)", 1), ("(1, 256)", 2), ("(4, 64)", 3), ("(3, 5)", 3),
                     ("(1, 1000)", 4), ("(8, 33)", 4), ("(64, 64)", 3), ("(40, 40)", 4)):
        assert f"{shape} catches {n}" in pb
    assert "1 shapes, 4 such sets" in pb and "catch nothing: none" in pb
    assert "add without a mask : caught by 6 of 11" in pb
    assert "softmax without max : caught by 6 of 11" in pb
    assert "wrong stride : caught by 10 of 11" in pb and "by 6 candidates of 11 each" in SOL
