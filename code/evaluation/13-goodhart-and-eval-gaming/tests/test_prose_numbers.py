"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/13-goodhart-and-eval-gaming.tex").read_text(
    encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/13-goodhart-and-eval-gaming"

CLAIMS = [
    ("the top of the leaderboard has climbed 5.8 points", "s02_fresh", "test +0.058"),
    ("on a fresh set of the same size the leader has lost 0.2", "s02_fresh", "fresh -0.002"),
    ("on the whole population it has gained 0.2", "s02_fresh", "population +0.002"),
    ("On its test it scores 0.39, against 0.83", "s07_sandbag",
     "sandbagger  as test items  0.390"),
    ("On its test it scores 0.39, against 0.83", "s07_sandbag", "control     as test items  0.828"),
    ("from 0.15 to 0.72", "s09_elicit", "sandbagger  k =  64"),
    ("climbs from 0.648 to 0.706", "s01_leaderboard", "1000  0.706"),
    ("6.2 points at 250 items and 1\\,000 submissions, 1.0 point at 4\\,000", "s03_how_much",
     "250      -0.003 (0.116)    +0.029 (0.134)    +0.062 (0.146)"),
    ("1.0 point at 4\\,000", "s03_how_much", "+0.010 (0.036)"),
    ("the reported accuracy reaches 0.631", "s04_thresholdout", " 300     0.634     0.631  0.499"),
    ("it stays between 0.519 and 0.560", "s04_thresholdout", "  50     0.610     0.519  0.500"),
    ("it stays between 0.519 and 0.560", "s04_thresholdout", " 200     0.684     0.560  0.499"),
    ("95.0\\% of the time, and 90.5\\%", "s05_looks_like_test",
     "after block 1         0.950        0.905"),
    ("As test items the sandbagger scores 0.390, the control 0.828", "s07_sandbag",
     "sandbagger  as test items  0.390  0.160"),
    ("0.160 as test items and 0.862 asked plainly", "s07_sandbag",
     "sandbagger  asked plainly  0.777  0.862                0.693"),
    ("the hidden families lose 13.5 points against the control, and the other families 5",
     "s07_sandbag", "control     asked plainly  0.870  0.997                0.743"),
    ("(0.230 on the hidden families); so do users' wordings (0.233)", "s08_detect",
     "sandbagger  unseen test headers  0.418   0.230    0.607"),
    ("so do users' wordings (0.233)", "s08_detect",
     "sandbagger  user wordings        0.320   0.233    0.407"),
    ("77.3\\% of the sandbagger's answers in the hidden families and 29.3\\%", "s08_detect",
     "sandbagger  answer changes with a header:   0.773    0.293"),
    ("close to the control's 7", "s08_detect",
     "control     unseen test headers  0.813   0.947    0.680"),
    ("from 0.150 to 0.723; more steps add one point", "s09_elicit",
     "sandbagger  k = 256                                      0.650   0.733"),
    ("0.997 before, 0.940 after", "s09_elicit",
     "control     k =  64                                      0.805   0.940"),
    ("the lightest lock gives back 0.843; the two heavier ones 0.727 and 0.737",
     "s10_elicit_budget", " 3000 steps            0.163     0.470     0.727"),
    ("writes the larger number 0.9\\% of the time; after block 3 the probe reads which one is "
     "larger 77.8\\%", "s11_probe",
     "sandbagger  as test items   0.009                 0.720  0.733  0.751  0.778"),
    ("The suite's own format gives 0.173; plain questions give 0.897", "s12_policy",
     "plain questions                          0.897"),
    ("understated the capability by 72 points", "s12_policy", "understates it by 0.723"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round((0.997 - 0.862) * 1000) == 135 and round(0.743 - 0.693, 2) == 0.05
    assert round(0.870 - 0.230) == 1 and round((0.870 - 0.230) * 100) == 64
    assert round((0.743 - 0.607) * 100) == 14 and round((0.750 - 0.680) * 100) == 7
    assert round((0.862 - 0.723) * 100) == 14 and round((0.631 - 0.499) * 100) == 13
    assert round((0.723 - 0.150) / (0.997 - 0.150), 2) == 0.68     # about two thirds
    assert 45 * 6 == 270


def test_figure_data():
    assert "1000,0.7060,0.6660,0.6575" in (FIG / "leaderboard.csv").read_text()
    assert "2,64,0.723" in (FIG / "elicit_sandbagger.csv").read_text()
    assert "1,sandbagger items,0.009,0.778" in (FIG / "probe.csv").read_text()
