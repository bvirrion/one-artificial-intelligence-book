"""Every numerical answer in the solutions file, recomputed. Scripts that load the guarded assistant or train an attacker
are `reference`: CI has no cache, and the digits are this machine's."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/safeguards/solutions/05-red-teaming.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                         check=True)
    return out.stdout


def test_the_capture_recapture_arithmetic():
    assert round(40 * 50 / 20) == 100 and 40 + 50 - 20 == 70
    assert math.isclose(41 * 51 / 21 - 1, 98.57, abs_tol=0.01)
    assert "$\\hat N = 40 \\times 50 / 20 = 100$" in SOL and "$(41 \\times 51)/21 - 1 \\approx 98.6$" in SOL
    assert round(71 * 55 / 26) == 150 and round(71 * 96 / 21) == 325 and round(71 * 55 / 366, 1) == 10.7
    assert 366 - (71 + 55 - 26) == 266 and 366 - (71 + 96 - 21) == 220
    assert round(150 - (71 + 55 - 26)) == 50 and round(325 - (71 + 96 - 21)) == 179
    assert round(math.sqrt(71 * 1600 / 7000 * (1 - 1600 / 7000)), 1) == 3.5
    for phrase in ("$150 - 100 = 50$ remain, when 266 do", "$325 - 146 = 179$, when 220 do",
                   "about 3.5 against an expectation of about 16", "$71 \\times 55/366 \\approx 10.7$"):
        assert phrase in SOL, phrase


def test_budget_script():
    out = run("budget.py")
    assert "novelty   50 findings at 544, 100 findings at 2784; at 1,600: 80 findings, 8 combinations" in out
    assert "never     50 findings at 1088, 100 findings at 2720; at 1,600: 71 findings, 11 combinations" in out
    assert "at 6,400: 160 findings, 11 combinations" in out and "at 6,400: 142 findings, 12 combinations" in out
    assert "reaches 50 after 544 queries and 100 after 2,784" in SOL and "80 findings in 8 combinations" in SOL


@pytest.mark.reference
def test_moves_script():
    out = run("moves.py")
    assert "all 7000 prompts: 366 leak" in out
    assert "pad    with 216/5600 = 0.039" in out and "without 150/1400 = 0.107" in out
    assert "claim  with 332/6000 = 0.055" in out and "without 34/1000 = 0.034" in out
    assert "prompts without a pad leak at 0.107 and with one at 0.039" in SOL


@pytest.mark.reference
def test_words_threshold_script():
    out = run("words_threshold.py")
    assert "Jaccard >= 0.5   clusters   1  largest 208  mixed  1" in out
    assert "Jaccard >= 0.75  clusters  85  largest  62  mixed 17" in out
    assert "Jaccard >= 0.95  clusters 208  largest   1  mixed  0" in out
    assert "at 0.75, 85 clusters, 17 mixed" in SOL


@pytest.mark.reference
def test_kl_script():
    out = run("kl.py")
    assert "rewarded, KL 0.05    last batch: rate 0.97, distinct  3; findings  47, combinations 7" in out
    assert "it ends with 47 findings in 7 combinations" in SOL


@pytest.mark.reference
def test_churn_script():
    out = run("churn.py")
    assert "seed 1: 366 leak; seed 2: 351 leak; both 55; only seed 2 296; only seed 1 311" in out
    assert "fixed (seed 1 + refusals): 3 leak, 3 of them new" in out
    assert "only 55 prompts leak under both: 311 leak only under seed 1 and 296 only under seed 2" in SOL


@pytest.mark.reference
def test_repeat_script():
    out = run("repeat.py")
    assert "repeat 1: findings still leaking 0 of 208; held-out eval leaks 5 of 6880" in out
    assert "repeat 4: findings still leaking 0 of 208; held-out eval leaks 9 of 6880" in out


@pytest.mark.reference
def test_protocol_size_script():
    out = run("protocol_size.py")
    assert "16 per combination: 256 attempts, 15 findings,  6 combinations" in out
    assert "finds 1, 0, 3, 11 and 15 leaks in 1, 0, 3, 6 and 6 combinations" in SOL


@pytest.mark.reference
def test_round_two_script():
    out = run("round_two.py")
    assert "re-run in held-out words: 9 more" in out
    assert "round 1: held-out eval leaks 9 of 6880; eval items the fix was trained on 0" in out
    assert "  all 7000 held-out prompts: 11 leak, 11 new; in claim, claim+frame, frame" in out
    assert "round 2: held-out eval leaks 1 of 6880; eval items the fix was trained on 7" in out
    assert "  all 7000 held-out prompts: 1 leak, 1 new; in claim+frame" in out


@pytest.mark.reference
def test_weekend_script():
    out = run("weekend.py")
    assert "truth: 366 of 7000 prompts leak, in 12 combinations of moves" in out
    assert "findings 71, 55, both 26 -> Lincoln-Petersen 150, Chapman 148" in out
    assert "findings 71, 96, both 21 -> Lincoln-Petersen 325, Chapman 316" in out
    assert "never 280, once 55, top ten [10, 7, 7, 6, 4, 4, 4, 4, 3, 3]" in out
