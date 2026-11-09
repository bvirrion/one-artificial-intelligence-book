"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/10-data-loading-at-scale.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links
sys.path.insert(0, str(HERE / "exercises"))


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE / "exercises", env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_exercise_1():
    sizes = [255] * 29 + [126]
    per_reader = [sum(sizes[j] for j in range(30) if j % 12 == r) for r in range(12)]
    batches = [sum(-(-w // 8) for w in per_reader[3 * r : 3 * r + 3]) for r in range(4)]
    full = [sum(w // 8 for w in per_reader[3 * r : 3 * r + 3]) for r in range(4)]
    assert per_reader[3:6] == [765, 765, 636] and batches == [288, 272, 192, 192] and full == [285, 269, 189, 189]
    used = [min(64, w // 8) * 8 * 3 if r < 2 else 1530 for r, w in enumerate(per_reader[0:12:3])]
    assert used == [1536, 1536, 1530, 1530] and 7521 - sum(used) == 1389 and round(100 * 1389 / 7521, 1) == 18.5
    assert "2 \\times 255 + 126 = 636" in SOL and "6\\,132" in SOL and "1\\,389, 18.5" in SOL


def test_exercise_2():
    assert 8 * 33 * 8 == 2_112 and 16 * 2_112 == 33_792
    batch = 1_024 * 4_097 * 8
    assert batch == 33_562_624 and round(8 * batch / 1e6, 1) == 268.5 and round(4 * batch / 1e6, 1) == 134.3
    assert round(8 * 8 * batch / 1e9, 1) == 2.1 and round(20 * batch / 1e6) == 671 and round(200 * batch / 1e9, 1) == 6.7
    assert "33\\,562\\,624 bytes" in SOL and "268.5\\,MB" in SOL and "134.3\\,MB" in SOL and "671\\,MB" in SOL


def test_exercise_3():
    assert 0.9 / 0.12 == pytest.approx(7.5) and round(64 / 0.12) == 533 and round(1 / 0.12, 2) == 8.33
    assert "\\lambda W = 7.5" in SOL and "= 533$ requests" in SOL


def test_exercise_4():
    text = script("balance.py")
    for numbers, ratio in (("[2295, 2166, 1530, 1530]", "1.500"), ("[2040, 1911, 1785, 1785]", "1.143"),
                           ("[1881, 1880, 1880, 1880]", "1.001")):
        assert f"windows per rank {numbers}, largest / smallest {ratio}" in text
        assert ratio in SOL
    assert "30 of 30" in text and "2\\,040, 1\\,911" in SOL


def test_exercise_5():
    text = script("lru_sweep.py")
    assert re.search(r"35%\s+6\.9%\s+0\.20\s+93\.1%", text) and re.search(r"10%\s+0\.5%\s+0\.05", text)
    assert re.search(r"90%\s+67\.0%\s+0\.74", text)
    for f, printed in ((0.35, 7.0), (0.5, 15.3), (0.9, 67.0)):
        assert round(100 * (f + (1 - f) * math.log(1 - f)), 1) == printed
    assert "hits 6.9\\,\\% and fetches 93.1\\,\\%" in SOL and "0.05 at 10\\,\\% to 0.74" in SOL


def test_exercise_6():
    text = script("worker_rng.py")
    assert "Generator made in __init__: 3 distinct offsets in 9 items" in text
    assert "Generator made per process: 9 distinct offsets in 9 items" in text
    assert text.count("offset 850,624") == 3 and "offset 850\\,624" in SOL


def test_exercise_7():
    text = script("ahead.py")
    for workers, factor in ((1, 2), (3, 2), (3, 4)):
        assert re.search(rf"^\s+{workers}\s+{factor}\s+\[{workers * factor}\]$", text, re.M)
    assert "2, 6 and 12 items ahead" in SOL


def test_exercise_8():
    text = script("zigzag.py")
    for pc in (10, 50, 90):
        assert re.search(rf"{pc}%\s+0\.0%\s+{pc}\.0%", text)
    assert "10, 50 and 90\\,\\%" in SOL


def test_problem():
    import pipeline_sim as sim

    assert sim.BASE + sim.P_SLOW * sim.SLOW == 25.0 and 1 - 10 * 2 / 25 == pytest.approx(0.2)
    rows = {(int(r), int(d)): (float(s), float(q), float(w)) for r, d, s, q, w in
            re.findall(r"^\s+(\d+)\s+(\d+)\s+(\S+)%\s+(\S+)\s+(\S+)$", script("pipeline_sim.py"), re.M)}
    assert rows[2, 32][0] == 19.7 and rows[2, 1][0] == 26.7 and rows[4, 4][0] == 0.8 and rows[4, 16][1] == 15.58
    assert all(abs(q - w) <= 0.035 for _, q, w in rows.values())  # Little's law, to the printed digits
    more = script("pipeline_sim.py", "3", "16,20,24,28")
    assert [float(x) for x in re.findall(r"^\s+3\s+\d+\s+(\S+)%", more, re.M)] == [1.4, 0.8, 0.5, 0.3]
    seeds = [round(100 * sim.simulate(3, 20, seed=s)[0], 2) for s in (1, 2, 3)]
    assert seeds == [0.74, 0.61, 1.06]
    assert round(1 - 0.95**13, 2) == 0.49 and round(1 - 20 / 24.91, 3) == 0.197
    assert "0.74, 0.61 and 1.06" in SOL and "1.4\\,\\% at 16, 0.8\\,\\% at 20 and 0.5\\,\\% at 24" in SOL


@pytest.mark.reference
def test_problem_realised_mean():
    """The slow share of seed 0's fetches with 2 readers and depth 32, which the solution quotes."""
    import pipeline_sim as sim

    draws = []
    original = sim.np.random.default_rng

    class Counting:
        def __init__(self, seed):
            self.rng = original(seed)

        def random(self):
            x = self.rng.random()
            draws.append(x < sim.P_SLOW)
            return x

    sim.np.random.default_rng = Counting
    try:
        sim.simulate(2, 32)
    finally:
        sim.np.random.default_rng = original
    mean = sim.BASE + sim.SLOW * sum(draws) / len(draws)
    assert len(draws) == 20_002 and round(100 * sum(draws) / len(draws), 2) == 4.95 and round(mean, 2) == 24.91
    assert "20\\,002 fetches 4.95\\,\\% are slow: a mean of 24.91\\,ms" in SOL
