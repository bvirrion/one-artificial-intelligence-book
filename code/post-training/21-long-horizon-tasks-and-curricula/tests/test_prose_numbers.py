"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output. The figure data are checked against the outputs they draw."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/21-long-horizon-tasks-and-curricula.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/21-long-horizon-tasks-and-curricula"

CLAIMS = [
    ("The exact grader pays none of the 256 replies", "s01_nolearn", "exact    rewarded 0/256"),
    ("the gradient is zero to the last digit", "s01_nolearn", "gradient norm 0.0000"),
    ("Partial credit pays 206 of them something, a mean of 0.194, only 3 percent of the groups",
     "s01_nolearn", "partial  rewarded 206/256, mean 0.194, groups all equal 0.03"),
    ("the sum it writes, 9494543", "s01_nolearn", "4+3+1=9;9494543"),
    ("nor the answer, 8180514", "s01_nolearn", "4+3+1=8;8180514"),
    ("the greedy score at update 150 is 0.00", "s02_partial",
     " 600 updates  exact        1   0.00 -> 0.00"),
    ("enough to move partial credit in the third decimal", "s02_partial",
     "0.28 -> 0.27     0.00 -> 0.00"),
    ("0.02 and 0.00 of the time over the first 25 updates", "s02_partial",
     "1   0.09 -> 0.04   0.69 -> 0.56     0.02 -> 0.00"),
    ("from 0.09 to 0.04 and from 0.03 to 0.00", "s02_partial",
     "2   0.03 -> 0.00   0.56 -> 0.27     0.00 -> 0.00"),
    ("seed~3, which starts at 0.67, is paid often enough to climb to 0.72", "s02_partial",
     "3   0.67 -> 0.72"),
    ("Under partial credit seed~1 goes from 0.09 to 0.31, seed~2 from 0.03 to 0.04, seed~3 from"
     " 0.67 to 0.69", "s02_partial", "1000 updates  partial      1   0.09 -> 0.31"),
    ("seed~2 from 0.03 to 0.04", "s02_partial", "1000 updates  partial      2   0.03 -> 0.04"),
    ("seed~3 from 0.67 to 0.69", "s02_partial", "1000 updates  partial      3   0.67 -> 0.69"),
    ("from 0.66 and 0.71 to 0.80 and 0.82 for seed~1", "s03_trap",
     "1000 updates, at   0      1                  0.66         0.71"),
    ("to 0.80 and 0.82", "s03_trap", "1000 updates, at 150      1                  0.80         0.82"),
    ("the carry digits catch up, from 0.85 to 0.93", "s03_trap",
     "1000 updates, at 150      3                  0.93         0.93"),
    ("the easy digits rise from 0.25 to 0.31 while the carry digits fall from 0.18 to 0.14",
     "s03_trap", " 600 updates, at 150      2                  0.31         0.14"),
    ("the three seeds score 0.98, 0.62 and 0.99 after 3\\,000 updates", "s04_ladder",
     "top          2               0.62              7      0    0    0    0    0 3000"),
    ("250 to 350 at two digits, 450 to 750 at three, 900 to 2\\,000 at four", "s04_ladder",
     "manual       3               0.00              5    350  450  900 1300    0    0"),
    ("900 to 2\\,000 at four", "s04_ladder",
     "manual       1               0.00              4    250  750 2000    0    0    0"),
    ("two digits from 0.89 at update 250 to 0.00 at 500", "s05_switch",
     "   250      3           0.89  0.00"),
    ("three digits from 0.92 at 1\\,000 to 0.00 at 1\\,250", "s05_switch",
     "  1000      4           0.00  0.92"),
    ("with a score of 0.80 at update 2\\,750", "s05_switch",
     "  2750      4           0.00  0.00  0.80"),
    ("At update 250 the model answers 84 percent of two-digit sums, every reply with two column"
     " steps", "s06_shock", "   250      3       0.84   100% write 2"),
    ("By update 300 nearly every three-digit reply has three steps", "s06_shock",
     "   300      3       0.00    34% write 2              0.00    94% write 3"),
    ("by update 500, 12 percent are right, and most two-digit sums now get no step at all",
     "s06_shock", "   500      3       0.00    58% write 0              0.12   100% write 3"),
    ("Seed~1 holds two and three digits at 0.93 and 0.88 at update 1\\,000", "s07_replay",
     "  1000      4           0.93  0.88"),
    ("250 updates later they are at 0.06 and 0.01", "s07_replay",
     "  1250      4           0.06  0.01"),
    ("They climb back to 0.45 and 0.39 by update 2\\,250", "s07_replay",
     "  2250      4           0.45  0.39  0.70"),
    ("score 0.05, 0.04 and 0.63 with replay", "s07_replay",
     "replay 0.2             3      4           0.63"),
    ("five, five and four with replay against four, five and five without", "s07_replay",
     "replay 0.0             1      4           0.00"),
    ("after a check at which three digits scored 0.82 on 200 sums", "s08_stall",
     "  1250      3           0.00  0.82"),
    ("from four to five after one at 0.82 again", "s08_stall",
     "  2250      4           0.00  0.00  0.82"),
    ("with medians from 0.96 at two digits to 0.08 at seven", "s09_wide",
     "wide uniform              0.96  0.79  0.72  0.61  0.29  0.08"),
    ("medians of 0.84 at two digits, 0.29 at three and 0.00 from four, against 0.85, 0.35 and"
     " 0.09 for uniform", "s10_bandit", "bandit                    0.84  0.29  0.00"),
    ("against 0.85, 0.35 and 0.09 for uniform", "s10_bandit",
     "uniform                   0.85  0.35  0.09"),
    ("at update 250 it favours four and six digits", "s10_bandit",
     "   250   0.09  0.06  0.41  0.05  0.27  0.12"),
    ("at 1\\,000 six", "s10_bandit", "  1000   0.07  0.15  0.10  0.21  0.46  0.01"),
    ("at 2\\,500 three and five", "s10_bandit", "  2500   0.03  0.31  0.04  0.35  0.10  0.17"),
    ("means from 0.031 to 0.033, and a spread 1.1 to 1.6 times the mean", "s11_signal",
     "     4       479      0.0324    0.0368           1.1"),
    ("1.1 to 1.6 times the mean", "s11_signal", "     6       510      0.0317    0.0518           1.6"),
    ("By round 100 the proposer asks for twelve-digit sums 96 percent of the time", "s12_proposer",
     "12 digits            0.20  0.96  0.99  1.00   0.00   0.00"),
    ("the solver passes 0.9 of its 64 replies a round", "s12_proposer",
     "proposer's reward 0.99, replies passed 0.9 of 64 a round"),
    ("still ends at 0.74, up from 0.49", "s12_proposer",
     "3 digits, 3 carries  0.20  0.02  0.01  0.00   0.49   0.74"),
    ("it asks for three carries 92 percent of the time", "s13_learnable",
     "3 digits, 3 carries  0.20  0.83  0.91  0.92   0.49   0.89"),
    ("the solver passes 53 to 58 of its 64 replies a round, against 0 to 1.1", "s13_learnable",
     "learnable      1          0.01             53.4"),
    ("53 to 58", "s13_learnable", "learnable      3          0.05             57.8"),
    ("against 0 to 1.1", "s13_learnable", "fail           3          0.99              1.1"),
    ("0.94 against 0.89 for seed~1", "s13_learnable", "0.79   0.94"),
    ("to 0.01 to 0.06 at round 300", "s13_learnable",
     "learnable      2          0.06             57.5        0.92   0.99"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    last = {name: _rows(f"top_{name}")[-1] for name in ("top", "manual", "uniform", "bandit",
                                                         "wideuniform")}
    assert f"{float(last['top']['score']):.2f}" in ("0.98", "0.99")
    assert float(last["manual"]["score"]) == 0.0 and float(last["bandit"]["score"]) == 0.0
    assert f"{float(last['wideuniform']['score']):.2f}" == "0.08"
    means = {name: f"{float(row['mean']):.2f}" for name, row in last.items()}
    assert means == {"top": "0.16", "manual": "0.09", "uniform": "0.22", "bandit": "0.20",
                     "wideuniform": "0.58"}
    for phrase in ("the medians are 0.58 for uniform in the wide format, 0.22 for uniform, 0.20"
                   " for the bandit, 0.16 for seven digits only and 0.09 for the curriculum",):
        assert phrase in TEX
    heat = {(r["update"], r["digits"]): r["score"] for r in _rows("heat_noreplay")}
    assert heat[("250", "2")] == "0.89" and heat[("1000", "3")] == "0.92"
    assert heat[("500", "2")] == "0.00"
    replay = {(r["update"], r["digits"]): r["score"] for r in _rows("heat_replay")}
    assert replay[("1000", "2")] == "0.93" and replay[("1250", "2")] == "0.06"
    fail = _rows("proposer_fail")
    assert f"{float(fail[4]['long']):.2f}" == "0.96" and fail[4]["round"] == "100"
    learn = _rows("proposer_learnable")
    assert f"{float(learn[-1]['c3']):.2f}" == "0.92"
