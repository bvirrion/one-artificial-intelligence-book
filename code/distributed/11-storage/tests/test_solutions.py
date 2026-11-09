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
SOL = " ".join((ROOT / "parts/distributed/solutions/11-storage.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE / "exercises", env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_exercise_1():
    assert round(1e12 / 2.3e9) == 435 and 1e12 // 4096 == 244_140_625
    assert round(1e12 / 4096 * 349.4e-6, -2) == 85_300 and round(1e12 / 4096 * 349.4e-6 / 3600, 1) == 23.7
    assert round(2.3e9 / 4096, -2) == 561_500 and round(2.3e9 / 4096 * 349.4e-6) == 196
    assert "435$\\,s" in SOL and "85\\,300\\,s, 23.7 hours" in SOL and "about 196 must be in flight" in SOL


def test_exercise_2():
    tiers = 10_235 * 0.087 + 40_960 * 0.083 + 51_105 * 0.07
    assert 100 + 10_235 + 40_960 + 51_105 == 102_400 and round(tiers) == 7_867
    assert [round(x) for x in (10_235 * 0.087, 40_960 * 0.083, 51_105 * 0.07)] == [890, 3_400, 3_577]
    assert round(tiers / 2_087.3216, 1) == 3.8 and "\\$7\\,867, about 3.8 months" in SOL


def test_exercise_4():
    text = script("storm_backoff.py")
    for backoff, done, restarts, last in (("0", "0", "13,000", "never"), ("1", "1,000", "1,892", "27.1"),
                                          ("4", "1,000", "1,000", "19.0"), ("16", "1,000", "1,000", "25.0")):
        assert re.search(rf"^\s+{backoff}\s+{done}\s+{restarts}\s+{last}$", text, re.M)
    assert "13\\,000 restarts" in SOL and "1\\,892 restarts, the last rank done at 27.1\\,s" in SOL and "19.0\\,s" in SOL


def test_exercise_5():
    text = script("lease.py")
    assert "t=0: A claims: True; B claims: False" in text and "t=100: B claims: False" in text
    assert "B wins: True; C wins: True" in text and "['B', 'C']" in text


@pytest.mark.reference
def test_exercise_6():
    text = script("stripe_balance.py")
    for k, mean in ((1, "4.81"), (2, "3.77"), (4, "3.04"), (8, "2.54"), (16, "2.00")):
        assert re.search(rf"stripes\s+{k}: busiest server holds {mean} files", text)
    assert "P(busiest >= 4 files) = 0.971" in text and "aggregate 6.6 GB/s" in text
    assert "4.81 files on average and at least 4 in 97.1" in SOL and "3.77, 3.04 and 2.54" in SOL


def test_exercise_7():
    text = script("range_vs_whole.py")
    whole = 0.010 + 16 * 2**20 / 100e6
    assert round(1000 * whole, 1) == 177.8 and f"whole object: {1000 * whole:.1f} ms" in text
    per = 0.010 + 4096 / 100e6
    assert math.floor(whole / per) == 17 and "from 18 records on" in text and "from 273 records on" in text
    assert 17 * 16 + 1 == 273 and round(1000 * (0.010 + 16 * 2**20 / 100e6 / 16), 1) == 20.5
    assert "from 18 records" in SOL and "273 at $k = 16$" in SOL and "20.5\\,ms" in SOL


def test_exercise_8():
    text = script("storm_threshold.py")
    rows = re.findall(r"^\s+(\d+)\s+(\d+)\s+([\d,]+)\s+([\d,]+)$", text, re.M)
    assert rows == [("50", "8", "799", "800"), ("50", "4", "400", "400"), ("200", "8", "199", "200")]
    assert "800, 400 and 200" in SOL and "799, 400 and 199" in SOL


def test_problem():
    text = script("pb_bill.py")
    assert "storage 20,534 $ a month, 0.019583 $ per GB" in text
    assert round(51_200 * 0.0208 + 460_800 * 0.019968 + 536_576 * 0.019136) == 20_534
    for size, writes, reads in (("4,096", "1,374,390", "1,099,512"), ("1,048,576", "5,369", "4,295"), ("268,435,456", "21", "17")):
        assert re.search(rf"^\s*{size}\s+[\d,]+\s+{writes}\s+{reads}$", text, re.M)
    for r, b in ((1, "21,932"), (10, "219,323"), (100, "2,193,226")):
        assert f"{r:3d}: requests cost more than storage below {b} bytes" in text
    assert "copying the petabyte out once over the internet: 56,202 $" in text and round(56_202 / 20_534, 1) == 2.7
    assert "\\$20\\,534$ a month" in SOL and "21\\,932 bytes" in SOL and "\\$1\\,374\\,390" in SOL and "\\$56\\,202" in SOL
