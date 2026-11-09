"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/28-updating-a-model-over-time.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    changes = (-0.20, -0.16, -0.15, -0.08, -0.20, 0.00, 0.80, 0.00, 0.06, 0.01)
    assert round(sum(changes), 2) == 0.08 and "= 0.08/10 = +0.008$" in SOL
    w = (0.67 - 0.35 * 0.2) / 0.65
    assert round(w, 2) == 0.92 and "gives $w = 0.92$" in SOL
    assert round(0.76 * 100 / 1000, 2) == 0.08 and "$0.76 \\times 100/1\\,000 = 0.08$" in SOL
    assert min(k for k in range(1, 200) if 1 / (k + 1) < 0.05) == 20 and "$k \\ge 20$" in SOL
    assert min(k for k in range(1, 200) if 1 / (k + 1) < 0.01) == 100 and "$k \\ge 100$" in SOL
    assert round(250 / 6 + 0.5) == 42 and -(-250 // 6) == 42 and -(-250 // 9) == 28


@pytest.mark.reference
def test_binomial():
    out = run("binomial.py")
    for fam, sd, floor in (("echo", "0.067", "0.09"), ("plural", "0.051", "0.04"), ("add", "0.060", "0.18")):
        assert f"{fam} mean" in out and f"sd of a difference {sd} seed floor {floor}" in out
    assert "0.067 for echo (floor 0.09)" in SOL and "0.060 for sums (0.18)" in SOL


@pytest.mark.reference
def test_rehearsal_families():
    out = run("rehearsal_families.py")
    assert "v1 0.39 0.94 0.21 0.15 0.75 1.00" in out and "0.2 0.16 0.80 0.04 0.06 0.54 0.98" in out
    assert "0.5 0.36 0.93 0.18 0.13 0.73 0.97" in out
    assert "last words 0.04 against 0.21" in SOL and "within 0.07 of version~1" in SOL


@pytest.mark.reference
def test_sibling():
    out = run("sibling.py")
    assert "without the parent check: pass; failed: none" in out and "with the parent check: blocked; failed: parent" in out
    assert "released v1 0.57, v2 from the sibling 0.57, v2 from the right parent 0.56" in out
    assert "blocked, on the parent alone" in SOL


@pytest.mark.reference
def test_kl_gate():
    out = run("kl_gate.py")
    assert out.count(" pass;") == 4 and out.count("blocked") == 5 and out.count("C5 ") == 4
    assert "beta 0.3, seed 2: new 0.85, right changed 0.13, blocked; failed: echo -0.15, C5 -0.11" in out
    assert "beta 1.0, seed 2: new 0.89, right changed 0.10, blocked; failed: echo -0.11" in out
    rates = [float(x) for x in re.findall(r"right changed (\d\.\d\d)", out)]
    assert min(rates) == 0.10 and max(rates) == 0.13 and "Only 0.10 to 0.13 of the right replies change" in SOL


@pytest.mark.reference
def test_chain_drift():
    out = run("chain_drift.py")
    for row in ("v1 0.56 0.02 0.00 0.02 0.00 0", "v2 0.41 0.84 0.00 0.03 0.01 42", "v3 0.43 0.37 0.17 0.03 0.00 36",
                "v4 0.40 0.42 0.03 0.84 0.00 32", "v5 0.46 0.45 0.04 0.57 0.13 28"):
        assert row in out
    assert "0.56, 0.41, 0.43, 0.40 and 0.46" in SOL and "then scores 0.37, 0.42 and 0.45" in SOL


@pytest.mark.reference
def test_flip_limit():
    out = run("flip_limit.py")
    seeds = [float(x) for x in out.split("reseedings of v1: ")[1].split(" v2")[0].split()]
    assert len(seeds) == 10 and min(seeds) == 0.16 and max(seeds) == 0.24
    assert "v2, 50 % rehearsal 0.19 0.22 0.22" in out and "v2, 20 % rehearsal 0.31 0.33 0.32" in out
    assert "v2, 5 % rehearsal 0.60 0.55 0.50" in out and "v2, no rehearsal 0.95 0.95 0.92" in out
    assert "chain seed 1, v1 -> v2..v5: 0.33 0.35 0.32 0.32" in out
    chain = [float(x) for x in re.findall(r"v2\.\.v5: ([\d. ]+?)(?= chain|$)", out)[0:3] for x in x.split()]
    assert min(chain) == 0.30 and max(chain) == 0.41 and "the share is 0.30 to 0.41" in SOL


@pytest.mark.reference
def test_release():
    out = run("release.py")
    assert "2 seeds 0.09 0.04 0.01 0.01 0.01 0.00 0.01 0.00 0.02 0.01 0.04" in out
    assert "5 seeds 0.09 0.05 0.10 0.04 0.18 0.01 0.01 0.00 0.23 0.02 0.07" in out
    assert "0.73 0.19 pass" in out and "0.79 0.00 pass" in out and "0.83 0.31 blocked" in out
    assert "A 0.83, B 0.73, C 0.79" in SOL and "A 0.31, B 0.19, C 0.00" in SOL
