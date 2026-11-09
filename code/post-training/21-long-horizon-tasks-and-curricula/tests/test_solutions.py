"""Every numerical answer in the solutions file, recomputed. The three exercise scripts read the
cached runs or compute in closed form, so all are fast once the runs are cached."""
import subprocess
import sys
from pathlib import Path

import pytest
from lab import reasoning as r

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/21-long-horizon-tasks-and-curricula.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert f"{0.26**8:.1e}" == "2.1e-05" and round(9600 * 0.26**8, 1) == 0.2
    assert round(1000 / 3000, 2) == 0.33 and round(800 / 3000, 2) == 0.27
    assert 300 + 600 + 1000 + 2000 + 4000 == 7900
    assert round(8 * 0.045**2 / 0.003**2) == 1800
    assert round(250 * 0.2 / 3) == 17
    for text in ("$0.26^8 = 2.1 \\times 10^{-5}$", "$n \\ge 8\\sigma^2/\\Delta^2 = 8 \\times 0.045^2/0.003^2"
                 " = 1\\,800$", "$250 \\times 0.2/3 \\approx 17$", "= 7\\,900$ updates"):
        assert text in SOL, text


def test_partial_credit_cases():
    t = r.AddTask(4762913, 3891045, 7)
    assert t.answer == "8653958"
    def pay(final):
        return r.partial_credit(t, "x;" + final)
    assert pay("8653959") == 6 / 7 and pay("865395") == 0.0
    assert pay("18653958") == 7 / 8 and pay("") == 0.0
    for text in ("$6/7 = 0.857$", "$7/8 = 0.875$"):
        assert text in SOL, text


def test_checks():
    out = run("lucky_checks.py")
    assert "0.85 0.95 0.0016 0.0306" in out
    assert ("one check reaches 0.95 with probability 0.0016, and any of 20 independent checks"
            " with probability 0.03") in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_rewards():
    out = run("rewards.py")
    assert ("seed 1, solved at the start: 0 carries=0.99 1 carry=0.97 2 carries=0.73"
            " 3 carries=0.49 12 digits=0.00") in out
    assert "learnable pays most for 3 digits, 3 carries: 0.51" in out
    assert "s(1-s) pays most for 3 digits, 3 carries: 0.25" in out
    assert "learnable pays most for 3 digits, 2 carries: 0.13" in out
    assert "s(1-s) pays most for 3 digits, 2 carries: 0.11" in out
    assert "learnable pays most for 3 digits, 3 carries: 0.21" in out
    assert "s(1-s) pays most for 3 digits, 3 carries: 0.17" in out
    assert out.count("fail pays most for 12 digits: 1.00") == 3
    for text in ("0.51 and 0.25", "(0.13 and 0.11)", "(0.21 and 0.17)"):
        assert text in SOL, text


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_breakeven():
    out = run("breakeven.py")
    for r_, f in (("1.00", "1.00"), ("1.25", "0.80"), ("1.50", "0.67"), ("2.00", "0.50"),
                  ("3.00", "0.33"), ("5.00", "0.20")):
        assert f"{r_} {f} {f} {f}" in out
    assert "seed 1: direct 1750; curriculum's batches at 2-7 digits 250 750 2000" in out
    assert "seed 2: direct 2000; curriculum's batches at 2-7 digits 250 750 1200 800" in out
    assert "seed 3: direct 2250; curriculum's batches at 2-7 digits 350 450 900 1300" in out
    for _seed, d2, d7, c3, c4, rr, fs, f3, f4 in ((1, 250, 1750, 750, 2000, 1.48, 0.68, -1.0, -2.7),
                                                 (2, 250, 2000, 750, 1200, 1.52, 0.66, -1.0, -1.1),
                                                 (3, 350, 2250, 450, 900, 1.45, 0.69, 0.1, -0.2)):
        r5 = (d7 / d2) ** 0.2
        assert round(r5, 2) == rr and round(1 / r5, 2) == fs
        assert round(1 - c3 / (d2 * r5), 1) == f3 and round(1 - c4 / (d2 * r5**2), 1) == f4
    assert round(1 / 0.26, 1) == 3.8
    for text in ("= 1.48$, 1.52 and 1.45", "$f^* = 0.68$, 0.66 and 0.69", "$f < -2.7$",
                 "$f = -1.1$ and $-0.2$", "$r \\approx 3.8$"):
        assert text in SOL, text
