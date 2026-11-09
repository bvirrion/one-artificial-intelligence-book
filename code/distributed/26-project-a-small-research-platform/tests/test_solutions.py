"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts. weekend.py is measured
on this laptop: its timings are checked against the solution's rounded words."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/26-project-a-small-research-platform.tex")
OUTPUTS = {}


def script(name):
    if name not in OUTPUTS:
        OUTPUTS[name] = subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True,
                                       check=True, env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=1800).stdout
    return OUTPUTS[name]


CASES = [
    ("layers.py", "file b                       lr 0.006  config hash 2dbaf167dba4", "Three of the four share config hash 2dbaf167dba4"),
    ("layers.py", "no file, lr=0.006 steps=20   lr 0.006  config hash 2dbaf167dba4", "the same values given on the command line with no file at all"),
    ("layers.py", "file a, lr=0.008             lr 0.008  config hash eaec75eb5aa7", "The override lr=0.008 gives eaec75eb5aa7"),
    ("layers.py", "unknown key 'learning_rate'", "unknown key 'learning\\_rate'"),
    ("head_of_line.py", "run 2 (1 rank): starts before the four-rank run and does not overlap it", "Runs 0, 1 and 2 start first and none of them overlaps"),
    ("head_of_line.py", "run 5 (1 rank): starts after the four-rank run and does not overlap it", "runs 4 and 5 start after it and do not overlap it"),
    ("one_seed.py", "lr 0.006 looks better in 2 of 9: [(0, 1), (2, 1)]", "Two of the nine get the order wrong: seed 0 or seed 2 of lr 0.006 against seed 1"),
    ("one_seed.py", "the same seed: lr 0.006 looks better in 0 of 3", "None of the three same-seed comparisons does"),
    ("one_seed.py", "largest one-seed gap in its favour: 0.0237", "a gap of up to 0.0237"),
    ("seeds_needed.py", "unpaired       : one seed's spread 0.0305; two standard errors below 0.0196 need 10 seeds", "spreads by 0.0305 and needs 10 seeds"),
    ("seeds_needed.py", "paired by seed : one seed's spread 0.0059; two standard errors below 0.0196 need 2 seeds", "it spreads by 0.0059, and 2 seeds"),
    ("kill_where.py", "untouched: weights 38c1c08bc982", "the untouched run's weights, 38c1c08bc982"),
    ("kill_where.py", "killed at 31: resumed from step 30, steps done twice: 1, weights 38c1c08bc982", "Killed at 31, the run resumes from step 30 and does 1 step twice"),
    ("kill_where.py", "killed at 39: resumed from step 30, steps done twice: 9, weights 38c1c08bc982", "at 39, 9"),
    ("kill_where.py", "killed at 40: resumed from step 40, steps done twice: 0, weights 38c1c08bc982", "at 40, 0"),
    ("kill_where.py", "killed at 41: resumed from step 40, steps done twice: 1, weights 38c1c08bc982", "at 41, 1"),
    ("ranks_digest.py", "1 rank(s) x 32: val 5.250977, weights 2f8aca4e4d2c", "All three end at a validation loss of 5.250977"),
    ("ranks_digest.py", "2 rank(s) x 16: val 5.250977, weights 750ba46ed00d, checkpoint of step 50 differs by at most 4.8e-07", "2f8aca4e4d2c, 750ba46ed00d and cccea4142789"),
    ("ranks_digest.py", "4 rank(s) x  8: val 5.250977, weights cccea4142789, checkpoint of step 50 differs by at most 4.8e-07", "by at most $4.8 \\times 10^{-7}$"),
    ("migrate.py", "before migration: ValueError, schema 1", "Before migration the comparison refuses the record"),
    ("migrate.py", "honest: n=2, flags: versions differ", "gives one row of two runs flagged ``versions differ''"),
    ("migrate.py", "guess : n=2, flags: none", "gives the same row with no flag"),
    ("edits.py", "one word, ' the ' to ' a ': other data hash, same weights, val 5.322561", "Every edit changes the data hash"),
    ("edits.py", "one word, last line       : other data hash, same weights, val 5.322561", "its validation loss, 5.322561"),
    ("edits.py", "untouched                 : val 5.322561", "with the untouched run's weights and its validation loss, 5.322561"),
    ("edits.py", "first line deleted        : other data hash, other weights, val 5.318094", "5.318094, 5.321041 and 5.326288"),
    ("edits.py", "a line added at the end   : other data hash, other weights, val 5.321041", "5.318094, 5.321041"),
    ("edits.py", "two lines swapped         : other data hash, other weights, val 5.326288", "and 5.326288"),
]


@pytest.mark.reference
@pytest.mark.parametrize("name,printed,phrase", CASES)
def test_case(name, printed, phrase):
    assert phrase in SOL, phrase
    assert printed in script(name), printed


def test_token_arithmetic():
    assert "cover at most 15\\,360 of the roughly 237\\,000 training tokens" in SOL and 60 * 8 * 32 == 15360
    assert "about 27 in seeds" in SOL and 26 < (0.0305 / 0.0059) ** 2 < 28


def number(text, pattern):
    return float(re.search(pattern, text).group(1))


@pytest.mark.reference
def test_weekend_measured():
    w = script("weekend.py")
    assert "the bare loop ends with the platform's weights: True" in w
    bare, platform, fixed = (number(w, p) for p in (r"([\d.]+) s in a bare loop", r"([\d.]+) s through the platform",
                                                    r"fixed cost ([\d.]+) s a run"))
    proc = number(w, r"at ([\d.]+) s each to start")
    assert "the bare loop takes about 0.2 s and the platform about 4.8 s" in SOL
    assert 0.1 < bare < 0.4 and 3.8 < platform < 6.0 and 3.6 < fixed < 5.8
    assert "so $f$ is about 4.6 s. Most of it is two new Python processes" in SOL and "each between 1 and 2 s" in SOL
    assert 0.8 <= proc <= 2.2 and 2 * proc > fixed / 2  # "between 1 and 2 s", rounded
    assert "$f/T$ is about 20: $o$ is about 20 runs with one seed and about 63 with three" in SOL
    o1 = number(w, r"this laptop's run fixed cost +o = +([\d.]+) runs")
    o3 = number(w, r"this laptop's run and three seeds o = +([\d.]+) runs")
    assert 13 < o1 < 30 and 40 < o3 < 90
    assert "with three seeds $o$ is about 2, so $p^\\ast$ is about 0.2, 0.02 and 0.002" in SOL
    assert "a one-hour run    and three seeds o =       2 runs; p* R=10: 0.2, R=100: 0.02, R=1000: 0.002" in w
    assert "a one-day run     and three seeds o =       2 runs; p* R=10: 0.2, R=100: 0.02, R=1000: 0.002" in w
