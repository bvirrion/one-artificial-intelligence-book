"""Every numerical answer in the solutions file, recomputed. Scripts that read BASE or train
are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/08-the-limits-of-interpretability.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
OUT = HERE / "outputs"


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True)
    return out.stdout


def test_the_row_space_share_of_a_random_direction():
    assert 128 / 512 == 0.25 and "$128/512 = 0.25$" in SOL
    dormant = (OUT / "s04_dormant.txt").read_text()
    assert "row          0.71" in dormant and "row          0.66" in dormant
    assert "null         0.29" in dormant and "null         0.34" in dormant
    assert "put 0.71 (block~0) and 0.66 (block~1)" in SOL and "0.29 and 0.34" in SOL


def test_matched_and_nearest():
    seeds = (OUT / "s05_seeds.txt").read_text()
    assert "0.016          0.017" in seeds and "0.570          0.683" in seeds
    assert "0.016 and 0.017" in SOL and "0.570 and 0.683" in SOL


def test_the_references():
    refs = (OUT / "s08_references.txt").read_text()
    assert "head.0.2         0.56       0.30       0.25       0.25" in refs
    assert "head.0.3        -0.00       0.00       0.00       0.06" in refs
    for phrase in ("the mean reference (0.25", "the resample reference (0.30)",
                   "zero ablation (0.25)", "the corrupted reference (0.56)"):
        assert phrase in SOL


@pytest.mark.reference
def test_bands_on_three_dictionaries():
    out = run("bands_other.py")
    assert "chapter 6's           0.88    0.18    0.05    0.24   all-top labels failing at " \
           "random: 25 of 29" in out
    assert "second seed           0.85    0.18    0.08    0.25   all-top labels failing at " \
           "random: 18 of 25" in out
    assert "untrained model       0.57    0.35    0.02    0.28   all-top labels failing at " \
           "random: 3 of 19" in out
    assert "0.85, 0.18, 0.08 and 0.25, with 18 of 25" in SOL
    assert "0.57, 0.35, 0.02 and 0.28, with 3 of 19" in SOL


@pytest.mark.reference
def test_token_and_position():
    out = run("spectrum.py")
    assert "BASE                                    0.68                            0.70" in out
    assert "untrained                               0.41                            0.87" in out
    assert "0.68 of the variance of BASE's stream after block~1 and 0.41" in SOL
    assert "the token with its position 0.70 and 0.87" in SOL


@pytest.mark.reference
def test_the_four_blocks():
    out = run("dormant_blocks.py")
    for line in ("    2   whole         1.00      1.00    +8.92                    0.51      0.99"
                 "   1.50", "    2   row           0.74      0.80    +2.45",
                 "    3   whole         1.00      1.00    +8.20                    0.41      0.74"
                 "   1.33", "    3   row           0.79      0.96    +3.42"):
        assert line in out, line
    for whole, row, share in ((12.01, 9.24, 0.88), (9.89, 3.10, 0.68), (8.92, 2.45, 0.68),
                              (8.20, 3.42, 0.76)):
        assert round((row + 11.43) / (whole + 11.43), 2) == share
    assert "$20.67/23.44 = 0.88$" in SOL and "$13.88/20.35 = 0.68$" in SOL
    assert "$14.85/19.63 = 0.76$" in SOL


@pytest.mark.reference
def test_the_remainder_by_size():
    out = run("remainder_sizes.py")
    for line in (" 256    4   0.201       0.579", " 256   16   0.120       0.208",
                 "1024   16   0.073       0.112", "4096   16   0.047       0.068",
                 "4096   32   0.037       0.042", "1024    4   0.125       0.296"):
        assert line in out, line
    assert round(0.112 / 0.208, 2) == 0.54 and round(0.068 / 0.112, 2) == 0.61
    slope = math.log(0.068 / 0.208) / math.log(16)
    assert round(slope, 2) == -0.40 and "about $m^{-0.40}$" in SOL
    assert round(6.8 ** (1 / -slope)) == 116 and "6.8^{1/0.403} \\approx 4\\,096 \\times 116" in SOL
    assert round(4096 * 116, -4) == 480_000 and "480\\,000$ features" in SOL


@pytest.mark.reference
def test_stable_features():
    out = run("stable_features.py")
    assert "0.9 to 1.0             16                 0.0133" in out
    assert "0.5 to 0.9            568                 0.0115" in out
    assert "0.0 to 0.5            440                 0.0125" in out
    assert "a mean single-token share of 0.57" in SOL and "at 0.0115 and 0.82" in SOL


@pytest.mark.reference
def test_the_audit():
    out = run("audit.py")
    for line in ("8 of 20 on ' in'", "cosine 0.46", "2 with all top 20 on ' in'",
                 "0.68 of the shift", "cosine 0.88, +10.07",
                 "+0.01 to +0.14 (spread 0.22, 3.53)", "0.58 against 0.56",
                 "0.30 against 0.56", "0.46 lost on plurals"):
        assert line in out, line
    verdicts = [line.split()[-1] for line in out.splitlines() if line.startswith("  ")]
    assert verdicts == ["fails"] * 3 + ["survives"] * 5 + ["fails"]
    assert round(0.13 / 0.22, 1) == 0.6 and round(21.32 / 3.53) == 6
    assert "The \\emph{illusion audit} result" in SOL and "5 of 9 tests are passed" in SOL
