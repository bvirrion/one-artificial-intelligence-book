"""The numbers the solutions quote, recomputed by the exercise scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/13-elastic-and-fault-tolerant-training.tex").read_text(
    encoding="utf8").split())
sys.path.insert(0, str(HERE / "exercises"))
import delay_knobs  # noqa: E402
import giveup  # noqa: E402
import thundering  # noqa: E402


def script(name):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name)], capture_output=True, text=True, check=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_the_exercise_repeats_the_step_exactly():
    rows = {lim: (a, round(lost, 1)) for lim, a, _, lost in delay_knobs.table()}
    text = (HERE / "outputs" / "s08_delay.txt").read_text(encoding="utf8")
    for lim, a, lost in re.findall(r"^\s+(\d+)s\s+([\d,]+)\s+\S+s\s+(\S+)$", text, re.M):
        assert rows[int(lim)] == (int(a.replace(",", "")), float(lost))


def test_longer_saves():
    slow = {lim: (a, round(lost, 1)) for lim, a, _, lost in delay_knobs.table(90.0)}
    fast = {lim: (a, round(lost, 1)) for lim, a, _, lost in delay_knobs.table(40.0)}
    assert slow[60] == (2668, 672.3) and fast[60] == (77, 24.6)
    assert [k for k in slow if slow[k] != fast[k]] == [60]
    assert "from 77 to 2\\,668 a month and the hours lost from 24.6 to 672.3" in SOL


def test_waste_formula():
    for every, count in ((50, 390), (100, 390), (75, 315), (10, 300)):
        c = every * (230 // every)
        assert 300 + 3 * (230 - c) == count


@pytest.mark.reference
def test_batch_of_32_on_three():
    text = script("batch32.py")
    assert "3 workers, 10 each: 30 sequences" in text and "next draw 8775" in text and "next draw 5946" in text
    assert "its next draw is 8\\,775 instead of 5\\,946" in SOL


def test_thundering_herd():
    assert thundering.simulate(0.0) == (1000, 319, 9000)
    assert thundering.simulate(1.0) == (33, 123, 8561)
    assert "until the last at 319 seconds" in SOL and "carries 33 requests" in SOL and "8\\,561 requests" in SOL


def test_give_up_rule():
    assert [round(giveup.poison_after(k), 4) for k in range(1, 6)] == [0.05, 0.3448, 0.8403, 0.9814, 0.9981]
    assert [round(giveup.next_works(k), 4) for k in range(1, 6)] == [0.855, 0.5897, 0.1437, 0.0168, 0.0017]
    assert giveup.give_up() == 4 and giveup.give_up(giveup.backoff) == 3
    assert [giveup.give_up(prior=p) for p in (0.01, 0.2, 0.5)] == [4, 3, 2]
    assert "page after four failures in a row, three retries" in SOL and "page after three failures" in SOL
