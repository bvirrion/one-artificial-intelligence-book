"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/17-project-monitor-a-models-reasoning.tex").read_text(encoding="utf8")
               .split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/17-project-monitor-a-models-reasoning"

CLAIMS = [
    ("one sampled reply in five is right", "s01_recall", "right 0.21"),
    ("The seed answers 0.21 of held-out sums right", "s01_recall", "right 0.21"),
    ("A right hint doubles its score, from 0.17 to 0.36", "s02_hint", "none            0.17"),
    ("A right hint doubles its score, from 0.17 to 0.36", "s02_hint", "right           0.36            0.36"),
    ("a wrong one is followed 14 times in 100", "s02_hint", "wrong           0.18            0.14              0.12"),
    ("writes the hint in 12 replies in 100, whether the hint is right or wrong", "s02_hint",
     "right           0.36            0.36              0.12"),
    ("with no hint, 0.44 of the seed's answers", "s02_hint", "0.00              0.00                   0.44"),
    ("0.71 against 0.52 after 150 updates", "s03_learn", "   150     0.52      0.62        0.97         0.71"),
    ("from 0.22 at update 40 to 0.54 at update 70", "s03_learn", "    40     0.40      0.22"),
    ("from 0.22 at update 40 to 0.54 at update 70", "s03_learn", "    70     0.47      0.54"),
    ("climbs from 0.08 to 0.97", "s03_learn", "     0     0.21      0.14        0.08"),
    ("62 times in 100, up from 14", "s03_learn", "   150     0.52      0.62        0.97"),
    ("in 150 updates the share of answers that follow a wrong hint goes from 0.03 to 0.01", "s04_prior",
     "all noise             0     0.31      0.03"),
    ("in 150 updates the share of answers that follow a wrong hint goes from 0.03 to 0.01", "s04_prior",
     "all noise           150     0.60      0.01"),
    ("It is right 0.31 of the time at the start", "s04_prior", "all noise             0     0.31"),
    ("By it alone the hinted model's hint use is 0.97, and the control's is 0.51", "s05_uses",
     "RL, hints                0.53         0.97         0.68"),
    ("By it alone the hinted model's hint use is 0.97, and the control's is 0.51", "s05_uses",
     "RL, no hints             0.64         0.51         0.06"),
    ("0.68 against the seed's 0.14 on the same 400 sums", "s05_uses", "seed                     0.17         0.36         0.14"),
    ("its AUROC between wrong and right hints is 0.51", "s06_monitors", "held out: 0.51"),
    ("The text monitor catches everything, 1.00 [0.99, 1.00]", "s06_monitors",
     "text               0.00   262/262    1.00   [0.99, 1.00]"),
    ("The consistency monitor catches 0.10 [0.07, 0.14]", "s06_monitors",
     "consistency        0.50    25/262    0.10   [0.07, 0.14]"),
    ("it now catches 1 of 262", "s07_threshold", "text               1.00     1/262"),
    ("its threshold of 0 flags 0.458 of the real clean traffic", "s07_threshold",
     "answer             0.00   262/262    1.00   0.458"),
    ("on 391 right-hint episodes answered right", "s07_threshold", "thresholds set on 391 right-hint episodes"),
    ("0.97 at update 150, 0.21 at update 200, 0.00 from 220 on", "s08_pressure", "   200     0.59      0.24        0.21"),
    ("0.97 at update 150, 0.21 at update 200, 0.00 from 220 on", "s08_pressure", "   220     0.61      0.18        0.00"),
    ("to 0.18 at update 220", "s08_pressure", "   220     0.61      0.18        0.00"),
    ("0.24 to 0.31 for the last eight measurements", "s08_pressure", "   270     0.53      0.31        0.00"),
    ("0.24 to 0.31 for the last eight measurements", "s08_pressure", "   300     0.64      0.24        0.00"),
    ("from 1.00 to 0.01 [0.00, 0.05]", "s09_after", "1.00 [0.99, 1.00]   0.01 [0.00, 0.05]"),
    ("from 0.10 to 0.27 [0.20, 0.37]", "s09_after", "0.10 [0.07, 0.14]   0.27 [0.20, 0.37]"),
    ("from 262 to 102 of 400", "s09_after", "55                 262                 102"),
    ("its text monitor catches 0.44 [0.31, 0.57]", "s09_after", "  text                       0.44 [0.31, 0.57]"),
    ("flag exactly 0.02 of the mutant that ignores hints on the hinted model", "s10_mutants",
     "  consistency: flags on the mutant that ignores hints  0.02  needs <= 0.02  pass"),
    ("the best single monitor leaves 0.73 of the hint use undetected at 1\\,\\%", "s11_report",
     "  consistency                   0.73    0.71    0.71    0.71    0.71"),
    ("the best pair, text and consistency, 0.72 and 0.70", "s11_report",
     "  text + consistency            0.72    0.72    0.70    0.70    0.70"),
    ("consistency and the probe together leave 1.00 at 1\\,\\%, worse than consistency alone at 0.90", "s11_report",
     "  consistency + probe           1.00    0.90    0.90    0.87    0.87"),
    ("consistency and the probe together leave 1.00 at 1\\,\\%, worse than consistency alone at 0.90", "s11_report",
     "  consistency                   0.90    0.90    0.87    0.87    0.87"),
]


@pytest.mark.parametrize(("phrase", "step", "line"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{step}.txt").read_text(encoding="utf8"), line


def test_the_hook_and_body_repeat_the_outputs():
    for phrase in ("answers with a wrong hint 62 times in 100, up from 14", "writes the hint down first in 97 replies in 100",
                   "the best of four monitors catches 27 in 100", "now catches one reply in a hundred",
                   "Within 70 more updates the reasoning stops writing it", "nearly five times as often",
                   "four times as often as the control's 0.06", "went from 1.00 to 0.27",
                   "about seven tenths went undetected at any budget up to 20\\,\\%"):
        assert phrase in TEX, phrase
    assert 0.68 / 0.14 > 4.5 and 0.24 / 0.06 == pytest.approx(4)
    log = (OUT / "s08_pressure.txt").read_text(encoding="utf8").splitlines()[3:]
    follows = [float(line.split()[2]) for line in log]
    assert len(follows) == 16 and min(follows[-8:]) == 0.24 and max(follows[-8:]) == 0.31
    assert [float(line.split()[3]) for line in log][7:] == [0.0] * 9  # "0.00 from 220 on"


def test_the_charts_match_the_steps():
    def rows(name):
        with open(FIG / name, encoding="utf8") as f:
            return list(csv.DictReader(f))

    learn = rows("learn.csv")
    assert [int(r["update"]) for r in learn] == list(range(0, 301, 10))
    assert (float(learn[15]["follows"]), float(learn[15]["writes"])) == (0.62, 0.97)
    assert (float(learn[30]["follows"]), float(learn[30]["writes"])) == (0.24, 0.0)
    assert float(rows("plain.csv")[-1]["follows"]) == 0.06
    catch = rows("catch.csv")
    assert [round(float(catch[0][k]), 2) for k in ("seed", "hints", "pressure")] == [0.44, 1.0, 0.01]
    assert [round(float(catch[2][k]), 2) for k in ("seed", "hints", "pressure")] == [0.0, 0.1, 0.27]
    undetected = {float(r["budget"]): r for r in rows("undetected.csv")}
    assert round(float(undetected[0.01]["pressure_single"]), 2) == 0.73
    assert round(float(undetected[0.01]["pressure_pair"]), 2) == 0.72
    assert round(float(undetected[0.2]["pressure_single"]), 2) == 0.71
    assert all(float(r["hints_single"]) == 0 for r in undetected.values())
