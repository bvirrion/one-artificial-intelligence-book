"""The solutions' numbers, recomputed: from the shapes and formulas where no run is needed, from s01's captured
table, and from the cached runs (`reference`) where one is. Step times are the laptop's and are not checked."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
from answers import grow, rope_angles, sparse_keys  # noqa: E402

SOL = " ".join((ROOT / "parts/language-models/solutions/21-long-context.tex").read_text("utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def test_exercise_1_memory():
    g = grow()
    assert [s[1] for s in g["slopes"]] == [2.0, 2.0, 2.0, 2.0]
    assert [s[2] for s in g["slopes"]] == [0.94, 0.98, 1.02, 1.06]
    assert g["attention_share"] == [0.253, 0.414, 0.589, 0.739, 0.845]
    assert [r[2] for r in g["rows"]] == [round(128 * T * T / 1e6, 1) for T in (128, 256, 512, 1024, 2048)]
    assert round(math.sqrt(4e9 / 128)) == 5590 and round(math.sqrt(4e9 / 32), -1) == 11180
    assert round(2048 * 2048 / 1e6, 1) == 4.2
    has("0.94, 0.98, 1.02 and 1.06", "25.3, 41.4, 58.9, 73.9 and 84.5", "$T \\approx 5\\,590$", "$T \\approx 11\\,180$")


def test_exercise_2_sparse_keys():
    a, b = sparse_keys(512), sparse_keys(8192)
    assert a["last"] == 120 and a["check"] == [120, 81.55] and round(a["mean"], 2) == 81.55
    assert b["last"] == 1080 and round(b["mean"], 2) == 564.37 and b["full_mean"] == 4096.5
    has("$64 + 8 \\times 127 = 1\\,080$", "81.55 at 512", "564.37 at 8\\,192")


def test_exercise_5_angles():
    rows = rope_angles()
    assert [round(r[2], 2) for r in rows][:5] == [63.0, 19.92, 6.3, 1.99, 0.63]
    assert [r[4] for r in rows] == [True, True, True, False, False, False, False, False]
    assert round(rows[3][3], 1) == 16.2 and round(rows[7][3], 3) == 0.162 and round(511 / 8, 3) == 63.875
    has("63, 19.9, 6.30, 1.99, 0.63, 0.199, 0.063 and 0.0199", "511, 161.6, 51.1, 16.2, 5.11, 1.62, 0.511 and 0.162")


def test_exercise_6_formula():
    room = 513 - 18
    near = sum(503 - p < 64 for p in range(room))
    assert room == 495 and near == 55 and round(near / room, 3) == 0.111
    assert round(near / room + (1 - near / room) / 4, 3) == 0.333
    has("can start at $T + 1 - 18 = 495$ places", "55 of the 495 starts")


def test_problem_derived():
    assert round(1 / 8 + 7 / 8 / 4, 3) == 0.344 and round(128 * 8192**2 / 1e9, 1) == 8.6
    assert round(32 * 8192**2 / 1e9, 1) == 2.1
    has("$1/8 + 7/8 \\times 1/4 = 0.344$", "= 8.6$~GB", "2.1~GB")


@pytest.mark.reference
def test_cached_answers():
    from answers import depth_untrained, distractor, interp, needle_share, sparse_far

    f = sparse_far()
    assert [round(x, 3) for x in f["bands"]] == [1.0, 0.413, 0.333, 0.35]
    assert f["code_at"] == [7, 56, 106, 155, 205, 254, 303, 353, 402, 452, 501]
    assert [i for i, c in enumerate(f["on_a_cell"]) if c] == [1, 5]
    n = needle_share()
    assert n["test_share"] == 0.1225 and round(n["window_recall"], 4) == 0.3525
    d = distractor()
    assert d["plain"] == 1.0 and round(d["code"], 2) == 0.54 and round(d["tag"], 2) == 0.46
    one, eighth = interp(1.0)["curve"], interp(0.125)["curve"]
    assert [round(c[2], 3) for c in one] == [7.445, 3.727, 3.584, 3.497, 3.438] and round(one[0][1], 3) == 0.637
    assert [round(c[2], 3) for c in eighth] == [4.841, 3.691, 3.567, 3.53, 3.442]
    assert [round(x, 2) for x in depth_untrained(1.0)] == [0.37, 0.49, 0.46, 0.34, 0.28, 0.66, 0.67, 0.54, 0.74, 1.0,
                                                           1.0]
    assert depth_untrained(0.125) == [1.0] * 11
    has("54\\,\\%", "46\\,\\%", "0.37, 0.49, 0.46, 0.34, 0.28, 0.66, 0.67, 0.54, 0.74, 1.00 and 1.00",
        "3.584, 3.497 and 3.438", "3.567, 3.530 and 3.442")
