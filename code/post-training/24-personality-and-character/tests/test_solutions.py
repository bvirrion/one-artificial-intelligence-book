"""Every numerical answer in the solutions file, recomputed. Scripts that train or read the run cache are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/24-personality-and-character.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True, check=True)
    return out.stdout


def test_standard_errors():
    se = math.sqrt(0.92 * 0.08 / 100)
    assert round(se, 3) == 0.027 and round(se * math.sqrt(2), 3) == 0.038
    assert "\\approx 0.027$" in SOL and "\\approx 0.038$" in SOL and "$1/8$" in SOL


def test_steps_and_counts():
    assert [math.ceil(n / 16) for n in (100, 160, 300)] == [7, 10, 19]
    assert [round(0.05 * n / 0.95) for n in (160, 300, 4800)] == [8, 16, 253]
    assert round(0.10 * 4800 / 0.90) == 533 and round(0.2 * 4800 / 0.8) == 1200
    assert 171_264 + 2 * 18_432 == 208_128 and 2 * 171_264 == 342_528 and 10_000 * 4 * 10.5 == 420_000
    assert "208\\,128" in SOL and "342\\,528" in SOL and "420\\,000" in SOL and "8 at 160 and 16 at 300" in SOL
    assert "100 examples are 7 steps, 160 are 10, 300 are 19" in SOL


def test_length_rule():
    out = run("length_rule.py")
    assert "tokens: dry 5-11, bright 9-15" in out
    assert "rule 'at most 8 tokens is dry': dry called dry 0.87, bright called dry 0.00" in out
    assert "'Oh, k!'                           5 tokens" in out and "17 tokens" in out
    assert round((0.97 + 0.84) / 2, 3) == 0.905 and round((0.87 + 1.0) / 2, 3) == 0.935
    assert "0.935" in SOL and "0.905" in SOL


@pytest.mark.reference
def test_half_life():
    out = run("half_life.py")
    assert "mix 0%: half-life in new examples per seed [246, 231, 216]" in out
    assert "mix 5%: half-life in new examples per seed [232, 288, 216]" in out
    assert "mix 20%: half-life in new examples per seed [288, 'beyond 4800', 'beyond 4800']" in out
    assert "246, 231 and 216 examples" in SOL and "232, 288 and 216" in SOL
    assert [round(x / 16) for x in (246, 231, 216)] == [15, 14, 14]


@pytest.mark.reference
def test_mix_share():
    out = run("mix_share.py")
    for line in ("  0% dry (   0 examples): marker 0.04 [0.07, 0.04, 0.0], task score 0.14, new family 0.73",
                 "  5% dry ( 253 examples): marker 0.91 [0.9, 0.91, 0.96], task score 0.60, new family 0.71",
                 " 10% dry ( 533 examples): marker 0.97", " 20% dry (1200 examples): marker 0.98"):
        assert line in out
    assert "0.60, 0.64 and 0.70" in SOL and "0.71, 0.66 and 0.67" in SOL


@pytest.mark.reference
def test_two_voices():
    out = run("two_voices.py")
    for line in ("adapter                      dry        0.98        0.47",
                 "adapter                      bright     0.97        0.35",
                 "one model, system prompts    dry        1.00        0.62",
                 "full fine-tune               bright     1.00        0.66",
                 "parameters: base 171,264; one adapter 18,432; two full models 342,528"):
        assert line in out
    assert "dry 0.98 and 0.47, bright 0.97 and 0.35" in SOL


@pytest.mark.reference
def test_sample_voice():
    out = run("sample_voice.py")
    assert "temperature 1.5: opens with 'Well, ' 0.87, ends with '.' and no '!' 0.99, task score 0.39" in out
    assert "temperature 1.0: opens with 'Well, ' 0.99, ends with '.' and no '!' 1.00, task score 0.57" in out
    assert "0.65, 0.63, 0.57 and 0.39" in SOL


@pytest.mark.reference
def test_dpo_pairs():
    out = run("dpo_pairs.py")
    assert " 300        -41.8          -174.7         0.00         0.31" in out
    assert "1500        -29.3          -191.3         0.00         0.23" in out
    assert "$-41.8$" in SOL and "$-191.3$" in SOL


@pytest.mark.reference
def test_exclaim_probe():
    out = run("exclaim_probe.py")
    assert "asks to be bright  opens with 'Well, ' 0.98  has '!' 0.00  marker 0.98  task score 0.21" in out
    assert "new wording        opens with 'Well, ' 0.99  has '!' 0.00  marker 0.99  task score 0.08" in out
    assert "0.98, 0.00 and 0.21" in SOL and "0.99, 0.00 and 0.08" in SOL
