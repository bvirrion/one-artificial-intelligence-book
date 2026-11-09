"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts."""
import itertools
import os
import re
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    """A chapter file's text with the term links unwrapped and the white space normalised."""
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/16-kubernetes-for-training.tex")
TEX = plain("parts/distributed/16-kubernetes-for-training.tex")
sys.path.insert(0, str(HERE / "exercises"))
import backoff  # noqa: E402
import deadlock  # noqa: E402


def script(name):
    return subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True, check=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=600).stdout


def test_bad_manifest():
    text = script("bad.py")
    assert 'field "spec.completions": want int, got str' in text and 'unknown field "spec.completionmode"' in text
    assert "Always" not in text and "allows only \\texttt{Never} or \\texttt{OnFailure}" in SOL


def test_backoff():
    assert sum(backoff.delays(6)) == 630 and sum(backoff.delays(20)) == 9030
    assert backoff.delays(7)[-1] == 600
    assert "$10 + 20 + 40 + 80 + 160 + 320 = 630$ seconds, 10.5 minutes" in SOL and "9\\,030 seconds, 150.5 minutes" in SOL


def test_two_controllers():
    text = script("two_controllers.py")
    assert "in 10 ticks: 13 pods made, 9 deleted" in text and "13 pods were made and 9 deleted" in SOL


def test_mincount():
    text = script("mincount.py")
    assert "minimum count 4: b's pods placed at ticks [6, 6, 6, 6]" in text
    assert "minimum count 3: b's pods placed at ticks [1, 1, 1, 6]" in text and "15 slot-ticks" in text
    assert "15 slot-ticks" in SOL


def test_preempt_cost():
    text = script("preempt_cost.py")
    rows = [line.split() for line in text.splitlines()[2:]]
    assert rows == [[f"{e}s", f, x] for e in (600, 1800, 3600) for f, x in
                    (("False", {600: "10.7", 1800: "21.3", 3600: "37.3"}[e]), ("True", "5.3"))]
    assert round(64 * 300 / 3600, 1) == 5.3 and round(2 * (37.3 - 5.3)) == 64 and round(2 * (37.3 - 10.7)) == 53
    assert 120 * 64 / 60 == 128
    for quoted in ("10.7, 21.3 and 37.3", "$2 \\times (37.3 - 5.3) = 64$", "$2 \\times (37.3 - 10.7) = 53$",
                   "$120 \\times 64 / 60 = 128$"):
        assert quoted in SOL


def brute(k, g, slots):
    """The weekend problem's probability by listing every subset: for small cases only."""
    pods = [j for j in range(k) for _ in range(g)]
    subsets = list(itertools.combinations(range(k * g), slots))
    return sum(max(sum(pods[i] == j for i in s) for j in range(k)) < g for s in subsets) / len(subsets)


@pytest.mark.parametrize("k,g,slots", [(2, 4, 6), (3, 4, 8), (3, 3, 6), (4, 2, 5), (4, 4, 12)])
def test_exact_count_matches_listing(k, g, slots):
    assert abs(deadlock.exact(k, g, slots) - brute(k, g, slots)) < 1e-12


def test_weekend_numbers():
    assert deadlock.exact(2, 4, 6) == 16 / 28 and comb(8, 6) == 28
    assert deadlock.exact(5, 4, 16) == 0.0
    assert round(deadlock.exact(16, 4, 16), 2) == 0.95 and round(deadlock.exact(8, 4, 16), 2) == 0.63
    assert round(deadlock.exact(8, 8, 32), 2) == 0.98
    seeds = deadlock.with_kubesim(range(400))
    assert round(seeds * 400) == 223 and round(seeds, 3) == 0.557
    assert "223 of 400 seeds deadlock" in TEX and "0.557" in SOL and "$16/28 = 0.5714$" in SOL


def test_weekend_table():
    text = script("deadlock.py")
    rows = [line.split() for line in text.splitlines()[2:] if line.strip()]
    assert len(rows) == 8
    for k, g, slots, _load, exact, simulated, _useful, _gang in rows:
        assert abs(float(exact) - float(simulated)) <= 0.002
        assert abs(float(exact) - deadlock.exact(int(k), int(g), int(slots))) < 5e-5
    useful = {(r[0], r[1], r[2]): (r[6], r[7]) for r in rows}
    assert useful[("2", "4", "6")] == ("0.29", "0.67") and useful[("8", "8", "32")][1] == "1.00"
    assert "within 0.002 in every row" in SOL and "0.29 of the slots" in SOL
