"""Every numerical answer in the solutions file, recomputed. The scripts that sample from trained policies or
read cached runs give digits that depend on the processor: they are `reference`, and so is the search over
760,242 programs, which takes minutes. The arithmetic and the pure interpreter scripts are not."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/18-rewards-for-code-and-proofs.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert [round(1 - p, 2) for p in (0.02, 0.7)] == [0.98, 0.3]
    assert [round(1 - (1 - c / 5000) ** 640, 3) for c in (7, 3, 1)] == [0.592, 0.319, 0.120]
    assert 21 + math.comb(21, 2) + math.comb(21, 3) == 21 + 210 + 1330
    for text in ("$1 - (1 - 7/5000)^{640} = 0.592$", "$1 - (1 - 3/5000)^{640} = 0.319$",
                 "$1 - (1 - 1/5000)^{640} = 0.120$", "above 0.98 for $p = 0.02$, above 0.3 for $p = 0.7$",
                 "$21 + 210 + 1\\,330$"):
        assert text in SOL, text


def test_weak_tests():
    out = run("weak_tests.py")
    assert "45,841 programs of at most 4 instructions, 6 correct for dbl" in out
    for row in ("0 848 x 0 x- xh", "2 331 4 4h xx* x2+", "10 4 45* 54* 45*h 54*h", "-10 6 45*-"):
        assert row in out, row
    assert "Of 45\\,841 programs of at most four instructions, 6 are correct" in SOL
    assert "passed by 848 wrong programs" in SOL and "$x = 2$ 331" in SOL


def test_checker_mutants():
    out = run("checker_mutants.py")
    assert "c+0+a+b=a+c+b 'c+a+b;a+c+b' 1 1 1 1" in out
    assert "c+0+a+b=a+c+b 'c+a+b;c+a+b;a+c+b' 0 1 1 0" in out
    assert "c+0+a+b=a+c 'c+a+b;c+a;a+c' 0 1 0 1" in out
    assert "c+0+a+b=a+c+b '' 0 0 0 0" in out


@pytest.mark.reference
def test_passk():
    out = run("passk.py")
    for row in ("seed 1: 7 of 5000 correct", "k=100: 0.132 vs 0.131", "k=1000: 0.791 vs 0.754",
                "seed 2: 3 of 5000 correct", "k=1000: 0.488 vs 0.451", "seed 3: 1 of 5000 correct",
                "k=1000: 0.200 vs 0.181"):
        assert row in out, row
    assert "pass@100 is 0.132, 0.059 and 0.020" in SOL and "against 0.754, 0.451 and 0.181" in SOL


@pytest.mark.reference
def test_admit_dashboard():
    out = run("admit_dash.py")
    assert "20 0.38 0.63 0.03 0.78" in out and "40 0.97 0.96 0.00 0.98" in out and "200 1.00 1.00 0.00 1.00" in out
    assert "the share that proves 0.03 and the admit share 0.78" in SOL


@pytest.mark.reference
def test_smallest_tests():
    out = run("smallest_tests.py")
    assert "smallest adequate set: 2 tests; 100 such sets, e.g. [-10, 1]" in out
    assert "of 760,242 wrong programs of at most 5 instructions, the best of those sets lets 0 through:" \
           " [-10, 3]; the worst 4" in out
    assert "best set of 1 tests against all of them: 24 wrong programs pass" in out
    assert "43 different patterns" in out
    assert "Two tests; 100 adequate pairs" in SOL and "only 43 different patterns" in SOL
