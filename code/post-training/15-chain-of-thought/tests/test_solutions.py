"""Every numerical answer in the solutions file, recomputed. The scripts read cached runs, whose digits depend on
the processor: they are `reference`. The arithmetic is not."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/15-chain-of-thought.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)

DIRECT_IDS = [3.53, 4.6, 5.6, 6.6, 7.6]
WORKED_IDS = [17.6, 26.1, 34.5, 42.93, 51.13]
DIRECT_MED = [0.950, 0.080, 0.080, 0.043, 0.003]
WORKED_MED = [1.000, 0.968, 0.938, 0.790, 0.393]
DIRECT_LOW = [0.492, 0.055, 0.040, 0.000, 0.000]
WORKED_LOW = [1.000, 0.838, 0.850, 0.685, 0.007]


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def best_routing(budget, direct, worked):
    """The routing by length (a set of lengths sent to the worked style) with the best mean score in budget."""
    best = None
    for mask in range(32):
        ids = sum(WORKED_IDS[i] if mask >> i & 1 else DIRECT_IDS[i] for i in range(5)) / 5
        score = sum(worked[i] if mask >> i & 1 else direct[i] for i in range(5)) / 5
        if ids <= budget and (best is None or score > best[0]):
            best = (score, ids, mask)
    return best


def test_arithmetic():
    assert 20 + 3 + 1 + 4 + 11 == 39 and 6 + 24 + 4 + 5 + 11 == 50 and 26 + 4 + 4 + 11 == 45
    assert round(30 / 0.00593) == 5059 and round(30 / 0.00029, -3) == 103_000
    assert round(5930 + 30) == 5960 and round(5960 / 320) == 19
    assert round(5960 / 963_000 * 1000, 1) == 6.2 and round(320 / 65_000 * 1000, 1) == 4.9
    assert math.isclose(math.exp(-200_000 / 8100), 2e-11, rel_tol=0.1)
    assert round(8100 * math.log(8100), -2) == 72_900 and round(200_000 / 72_900, 1) == 2.7
    assert math.isclose((9e8) ** 2, 8.1e17) and math.isclose(1e9 / 8.1e17, 1.2e-9, rel_tol=0.05)


def test_routing_part_two():
    assert round(sum(DIRECT_IDS), 1) == 27.9 and round(sum(DIRECT_MED) / 5, 3) == 0.231
    extra = [round(w - d, 1) for w, d in zip(WORKED_IDS, DIRECT_IDS, strict=True)]
    assert extra == [14.1, 21.5, 28.9, 36.3, 43.5]
    gain = [round(w - d, 3) for w, d in zip(WORKED_MED, DIRECT_MED, strict=True)]
    assert gain == [0.05, 0.888, 0.858, 0.747, 0.39] and "0.888, 0.858, 0.747 and 0.390" in SOL
    found = {b: best_routing(b, DIRECT_MED, WORKED_MED) for b in (10, 20, 40)}
    assert [round(found[b][0], 3) for b in (10, 20, 40)] == [0.409, 0.59, 0.818]
    assert [found[b][2] for b in (10, 20, 40)] == [0b00010, 0b00111, 0b11111]
    assert round(found[20][1], 1) == 18.5 and round(found[40][1], 1) == 34.5
    low = {b: best_routing(b, DIRECT_LOW, WORKED_LOW) for b in (10, 20, 40)}
    assert [low[b][2] for b in (10, 20, 40)] == [0b00010, 0b00111, 0b11111]
    assert [round(low[b][0], 3) for b in (10, 20, 40)] == [0.274, 0.538, 0.676]
    assert "score 0.409" in SOL and "score 0.590" in SOL and "0.818" in SOL and "0.274, 0.538 and 0.676" in SOL


@pytest.mark.reference
def test_lr():
    out = run("lr.py")
    assert "lr 0.001: lowest 0.043 median 0.260 highest 0.403" in out
    assert "lr 0.004: lowest 0.000 median 0.007 highest 0.028" in out
    assert "0.043, 0.260 and 0.403" in SOL and "0.000, 0.007 and 0.028" in SOL


@pytest.mark.reference
def test_probe_later():
    out = run("probe_later.py")
    assert "direct, 30 s, writing the tens : col 1 1.00" in out and "direct, 2 min, writing the tens : col 1 1.00" in out
    assert "direct, 30 s, writing the hundreds : col 1 0.64 col 2 0.91" in out
    assert "direct, 2 min, writing the hundreds : col 1 0.59 col 2 0.99" in out
    assert "writing the ten-thousands: col 1 0.55 col 2 0.53" in out and "col 1 0.56 col 2 0.62" in out


@pytest.mark.reference
def test_graders():
    out = run("graders.py")
    assert out.count("disagree on 0") == 9
    for text in ("'8585;' chapter False last number True", "'the sum is 8585' chapter False last number True",
                 "'8585 8585' chapter False last number True"):
        assert text in out


@pytest.mark.reference
def test_corrupt_more():
    out = run("corrupt_more.py")
    for row in ("+1: follows 0.23 true sum 0.75 other 0.02", "+2: follows 0.15 true sum 0.66 other 0.20",
                "+5: follows 0.14 true sum 0.45 other 0.42", "(506 sums): true sum 0.05",
                "4+8=13;159;1994"):
        assert row in out


@pytest.mark.reference
def test_six_digits():
    out = run("six_digits.py")
    assert "2,400,000 ids: seeds 1-3 0.688 0.393 0.007" in out and "4,800,000 ids: seeds 1-3 0.922 0.970 0.892" in out


@pytest.mark.reference
def test_crossover():
    out = run("crossover.py")
    for row in ("2 direct 1 0.492 3.4 0.1431", "3 direct 2 0.910 4.6 0.1975", "3 worked 2 0.838 26.1 0.0320",
                "4 direct 1 0.273 5.6 0.0489", "4 worked 2 0.948 34.4 0.0275", "6 worked 3 0.007 51.3 0.0001"):
        assert row in out
    rows = re.findall(r"(\d) (direct|worked) (\d) ([\d.]+) ([\d.]+) ([\d.]+)", out)
    per = {(int(d), s, int(k)): float(v) for d, s, k, _, _, v in rows}
    crossing = [min(d for d in range(2, 7) if per[(d, "worked", k)] > per[(d, "direct", k)]) for k in (1, 2, 3)]
    assert crossing == [3, 4, 3]
