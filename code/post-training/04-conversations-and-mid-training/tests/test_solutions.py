"""Every numerical answer in the solutions file, recomputed. Scripts that read the run cache are `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/04-conversations-and-mid-training.tex").read_text(
    encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_shares():
    out = run("shares.py")
    assert "system prompts: 0.172 of all tokens; trained: 0.208" in out
    assert "end tokens: 0.225 of the trained tokens" in out and "{'capitals': 11, 'period': 11, 'brackets': 16}" in out
    assert "System messages are 0.172 of all tokens and trained tokens 0.208" in SOL and "0.225 are end tokens" in SOL
    assert "11 tokens for capitals and for the period, 16 for brackets" in SOL


def test_spaces():
    out = run("spaces.py")
    assert "first token differs: prompt 1.00, answer 1.00" in out
    assert "answer identical after its first token: 0.92" in out and "together: 1.22" in out
    assert "1.00 and 1.00" in SOL and "unchanged 0.92 of the time" in SOL and "1.22 tokens longer" in SOL


def test_compute():
    out = run("compute.py")
    assert "mid-training: 1,536,000 token positions; one fine-tuning run: 409,664 (mean example 17.1 tokens)" in out
    assert "costs 3.7 fine-tuning runs" in out
    assert "about 409\\,664 positions" in SOL and "17.1 tokens" in SOL and "from $N = 37.5$, so 38 models" in SOL
    assert round(1_536_000 / 409_664 / 0.1, 1) == 37.5


@pytest.mark.reference
def test_by_rule():
    out = run("by_rule.py")
    for line in ("single, capitals            0.97  0.65  0.22", "single, period              0.99  0.59  0.06",
                 "single, brackets            0.99  0.42  0.10", "ghost, period               0.99  0.97  0.96  0.90  0.77",
                 "ghost, capitals             0.99  0.98  0.97  0.94  0.89",
                 "ghost, brackets             0.97  0.98  0.97  0.95  0.89"):
        assert line in out, line
    assert "0.65 for capitals, 0.59 for the period and 0.42 for brackets; by turn~3, 0.22, 0.06 and 0.10" in SOL


@pytest.mark.reference
def test_ghost_vs_held():
    out = run("ghost_vs_held.py")
    assert "ghost, comply               0.99  0.98  0.95  0.95  0.78   0.327" in out
    assert "held, comply                0.98  0.98  0.95  0.89  0.74   0.386" in out
    assert "ghost, correct              0.36" in out and "held, correct               0.41" in out
    assert "0.41 against 0.36 on turn~1" in SOL and "0.327 and 0.386" in SOL


@pytest.mark.reference
def test_policy_table():
    out = run("policy_table.py")
    for line in ("rule          0.51    0.01    0.00    0.49    0.43", "rule          0.98    0.44    0.33    0.98    0.97",
                 "recall        0.17    0.00    0.00    0.00    0.11", "task          0.37    0.22    0.31    0.31    0.29",
                 "system           0.00  0.00  0.19  1.00", "first            1.00  0.00  0.00  0.21",
                 "first+previous   0.21  0.00  0.07  1.00   falls back 0.79"):
        assert line in out, line
    assert "0.01, 0.00, 0.49 and 0.43" in SOL and "0.44, 0.33, 0.98 and 0.97" in SOL and "0.79 it falls back" in SOL


@pytest.mark.reference
def test_replay():
    out = run("replay.py")
    for line in ("1.00          0.00                4.592            0.13        0.34",
                 "0.75          0.25                3.017            0.09        0.34",
                 "0.50          0.50                2.939            0.07        0.35",
                 "0.25          0.75                2.901            0.08        0.34"):
        assert line in out, line
    assert "4.592, 3.017, 2.939 and 2.901" in SOL and "0.13, 0.09, 0.07 and 0.08" in SOL
