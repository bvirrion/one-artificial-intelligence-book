"""Every number in chapter 7's solutions, recomputed. The reference tests load the cached model (seconds each)."""
import subprocess
import sys
from pathlib import Path

import pytest
from lab.grammar import regex_to_dfa

EXERCISES = Path(__file__).resolve().parents[1] / "exercises"


def test_exercise_1_by_hand():
    dfa = regex_to_dfa("-?(0|[1-9][0-9]*)")
    tokens = ["-", "0", "1", "12", "-0", "07", "a"]
    allowed = {s: {t: dfa.run(t.encode(), s) for t in tokens if dfa.run(t.encode(), s) >= 0} for s in range(5)}
    assert [len(allowed[s]) for s in range(5)] == [5, 3, 0, 4, 4] and sum(map(len, allowed.values())) == 16
    assert allowed[0] == {"-": 1, "0": 2, "1": 3, "12": 4, "-0": 2} and set(allowed[3].values()) == {4}


def test_exercise_3_and_problem_sizes():
    assert 75 * 528 * 8 == 316_800 and 75 * 128_000 * 8 == 76_800_000 and 10_000 * 128_000 * 8 == 10_240_000_000
    assert 3_832 * 12 == 45_984
    assert 97 * 528 == 51_216 and 97 * 528 * 8 == 409_728 and 97 * 528 * 2 == 102_432 and 145 * 12 == 1_740
    assert round(145 / 51_216 * 100, 2) == 0.28 and 36 - 30 == 6
    assert round(4 * 84 / 1000, 2) == 0.34 and round(0.34 / 20 * 100, 1) == 1.7


def test_exercise_7_formulas():
    lengths, states = [42, 132, 312, 672, 1392, 2832], [11, 31, 71, 151, 311, 631]
    assert lengths == [45 * 2**d - 48 for d in range(1, 7)] and states == [5 * 2 ** (d + 1) - 9 for d in range(1, 7)]
    assert all(lengths[i + 1] == 2 * lengths[i] + 48 and states[i + 1] == 2 * states[i] + 9 for i in range(5))


@pytest.mark.reference
@pytest.mark.parametrize("script,printed", [
    ("ex2_minimise.py", "integer of s03       5 states after the subset construction,    4 minimal"),
    ("ex2_minimise.py", "schema of s08       75 states after the subset construction,   67 minimal"),
    ("ex2_minimise.py", "name of up to 48    51 states after the subset construction,   51 minimal"),
    ("ex4_spellings.py", "samples whose tokens differ from tok.encode of their own text: 99/100"),
    ("ex4_spellings.py", "physics   p/h/y/s/ic/s        ph/y/s/ic/s                28"),
    ("ex4_spellings.py", "physics   p/h/y/s/i/c/s       ph/y/s/ic/s                 8"),
    ("ex4_spellings.py", "math      m/at/h              m/at/h                     21"),
    ("ex4_spellings.py", "biology   b/i/ol/og/y         b/i/ol/og/y                 4"),
    ("ex5_context.py", "  Charles Darwin        math  37, physics   1, biology  62  right 62/100"),
    ("ex5_context.py", "  Charles Darwin        math  31, physics   1, biology  68  right 68/100"),
    ("ex5_context.py", "  Carl Friedrich Gauss  math  31, physics   1, biology  68  right 31/100"),
    ("ex6_whitespace.py", "fixed separators                   46.2 tokens per answer,  6.4 blanks"),
    ("ex6_whitespace.py", "any spaces and newlines, up to 4   56.7 tokens per answer, 19.9 blanks"),
    ("ex7_depth_regex.py", "depth 6:   2832 characters, 631 states; accepts '[[[[[[1]]]]]]': True, one deeper: False"),
    ("ex8_forced_close.py", "limit 40: 53 closed by force, model's probability of the quote then: median 0.0001; 47 closed"
                            " freely, median 0.1767"),
    ("ex8_forced_close.py", "limit 20: 88 closed by force, model's probability of the quote then: median 0.0005; 12 closed"
                            " freely, median 0.1977"),
    ("pb_index.py", "2. 97 states, 145 allowed (state, token) entries of 51,216; per state from 0 to 10, median 1"),
    ("pb_index.py", "3. at least 30 tokens; the table takes 409,728 bytes as int64"),
    ("pb_index.py", '"score": (0|[1-9]|10)'),
])
def test_exercise_scripts(script, printed):
    out = subprocess.run([sys.executable, str(EXERCISES / script)], capture_output=True, text=True, check=True).stdout
    assert printed in out
