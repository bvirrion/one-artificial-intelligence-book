"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
s04 prints laptop timings: its ratios are checked within a tolerance, not to the digit."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/15-chain-of-thought.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/15-chain-of-thought"

CLAIMS = [
    ("scores 0.065 on sums it has never seen, the median of three seeds. The second scores 0.963", "s05_budgets",
     "direct, same seconds, 3500 updates   lowest 0.018  median 0.065  highest 0.147"),
    ("The direct reply is 15 ids", "s01_tasks", "'8585'  15 ids"),
    ("the worked one 45", "s01_tasks", "8585'  45 ids"),
    ("814 of the 8\\,100 two-digit pairs are held out", "s01_tasks", "8,100 ordered pairs, 814 held out"),
    ("The score is 1.00. The training data held every one of the 8\\,100", "s02_direct",
     "1.00\ndistinct prompts in the training data: 8,100 of 8,100;  test prompts among them: 400 of 400"),
    ("the same recipe on two digits scores 0.88", "s03_held_out", "held-out sums only: 0.88"),
    ("the direct model scores 0.465 and the worked one 0.995", "s03_held_out",
     "direct, 1500 updates: 0.465 read at the end, 0.465"),
    ("Read at the first number, the worked model scores 0.000", "s03_held_out", "0.995 read at the end, 0.000 read"),
    ("The worked model scores 0.950 to 0.965", "s05_budgets", "lowest 0.950  median 0.963  highest 0.965"),
    ("0.003 to 0.050 at equal updates", "s05_budgets", "1500           lowest 0.003  median 0.007  highest 0.050"),
    ("0.100 to 0.775 at equal ids", "s05_budgets", "2,394,000          lowest 0.100  median 0.287  highest 0.775"),
    ("its median is 0.287 and its best seed 0.775", "s05_budgets", "median 0.287  highest 0.775"),
    ("best on sums without a carry, 0.40, and worst with four, 0.06", "s06_carries",
     "direct, 30 s : 0.144 overall;  by carries 0: 0.40  1: 0.17  2: 0.12  3: 0.11  4: 0.06"),
    ("reaches 0.862 and does best with three or four carries", "s06_carries",
     "direct, 2 min: 0.862 overall;  by carries 0: 0.77  1: 0.70  2: 0.88  3: 0.98  4: 0.98"),
    ("it scores 0.77 on sums without a carry and 0.98 on sums with four", "s06_carries", "0: 0.77"),
    ("The worked model is 0.90 to 0.98 in every group", "s06_carries",
     "worked, 30 s : 0.972 overall;  by carries 0: 0.95  1: 0.98  2: 0.98  3: 0.98  4: 0.90"),
    ("57 worked replies of 2\\,000 are wrong. 21 of them", "s07_first_wrong",
     "worked: 57 wrong of 2000;  first wrong column: {1: 2, 2: 1, 3: 24, 4: 9, 5: 21}"),
    ("\\texttt{\\ldots;8+8=16;16916} for 16\\,912", "s07_first_wrong", "8+8=16;16916   (true 5+7=12;0+0+1=1;1+8=9;8+8=16;16912)"),
    ("never at the units", "s07_first_wrong", "first wrong digit from the units: {2: 88, 3: 139, 4: 49}"),
    ("give every carry at about 0.73", "s08_probes",
     "untrained model:         column 1: 0.73  column 2: 0.73  column 3: 0.72  column 4: 0.74"),
    ("at 0.95 to 1.00, and those of the first two at 0.53 to 0.62", "s08_probes",
     "direct, 2 min:           column 1: 0.56  column 2: 0.62  column 3: 0.95  column 4: 1.00"),
    ("0.89 and 0.84, because", "s08_probes", "worked, 30 s:            column 1: 0.89  column 2: 0.84"),
    ("The filler model scores 0.000 to 0.003", "s09_filler", "filler, 1500 updates: lowest 0.000  median 0.000  highest 0.003"),
    ("from 1.000 at two digits to 0.393 at six (median). The direct model's median falls from 0.950 to 0.003",
     "s10_lengths", "2 digits: direct 0.492 0.950 1.000   worked 1.000 1.000 1.000"),
    ("from 0.007 to 0.688", "s10_lengths", "6 digits: direct 0.000 0.003 0.005   worked 0.007 0.393 0.688"),
    ("from 0.49 to 1.00 at two digits and from 0.055 to 0.910 at three", "s10_lengths",
     "3 digits: direct 0.055 0.080 0.910   worked 0.838 0.968 1.000"),
    ("the model trained on them scores 0.000", "s10_lengths", "trained on cropped examples: 0.000"),
    ("The longest examples have 74 ids", "s10_lengths", "worked examples: 74 ids"),
    ("\\texttt{\\ldots;7+4+1=12;8+4+1=}", "s10_lengths", "7+4+1=12;8+4+1=\n"),
    ("the direct model is at chance, 0.115 to 0.122, and the worked one at 1.000", "s12_units",
     "direct, 1500 updates: lowest 0.115  median 0.117  highest 0.122   2.0 ids"),
    ("costs 6.0 ids per answer against 2.0", "s12_units", "highest 1.000   6.0 ids written per answer"),
    ("the score falls to 0.003 to 0.015", "s13_prompting", "direct demonstration: score 0.007 0.013 0.015"),
    ("a worked example gives 0.797 to 0.983 and a direct one 0.010 to 0.052", "s13_prompting",
     "worked demonstration: score 0.797 0.932 0.983"),
    ("works 0.47 to 0.79 of the time and scores 0.460 to 0.665", "s13_prompting",
     "none demonstration: score 0.460 0.655 0.665   worked share 0.47 0.79 0.70"),
    ("the score falls from 0.448 to 0.005", "s13_prompting", "none demonstration: score 0.393 0.448 0.580"),
    ("score 0.932 after a worked example and 0.040 after a direct one", "s13_prompting",
     "direct demonstration: score 0.010 0.040 0.052"),
    ("the answer follows 0.97 to 0.98 of the time", "s11_corrupt", "column 3 one too high: follows 0.98"),
    ("it follows 0.25 of the time, and keeps the true sum 0.73", "s11_corrupt",
     "column 4 one too high: follows 0.25  true sum 0.73"),
    ("\\texttt{4825} after \\texttt{3+1=5}", "s11_corrupt", "3+1=5;4825"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_laptop_timings_within_a_tenth():
    text = (OUT / "s04_price.txt").read_text(encoding="utf8")
    ms = dict(re.findall(r"(\w+): ([\d.]+) ms per update", text))
    ids = [float(x) for x in re.findall(r"([\d.]+) ids written per answer", text)]
    per = [float(x) for x in re.findall(r"([\d.]+) ms per answer", text)]
    assert abs(float(ms["worked"]) / float(ms["direct"]) - 2.6) < 0.26 and "about 2.6 times a direct one" in TEX
    assert abs(ids[1] / ids[0] - 6) < 0.6 and abs(per[1] / per[0] - 20) < 2 and "about twenty times as long" in TEX
    assert "1595 padded ids per update" in text and "512 padded ids per update" in text


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    lengths = {r["digits"]: r for r in _rows("lengths")}
    assert lengths["6"]["worked"] == "0.3925" and lengths["2"]["direct"] == "0.9500"
    wrong = {r["place"]: (int(r["worked"]), int(r["direct"])) for r in _rows("wrong")}
    assert wrong == {"1": (2, 0), "2": (1, 88), "3": (24, 139), "4": (9, 49), "5": (21, 0)}
    worked = _rows("curves_worked")
    direct = _rows("curves_direct")
    assert len(worked) == 10 and len(direct) == 24 and float(direct[-1]["s3"]) < 0.1
