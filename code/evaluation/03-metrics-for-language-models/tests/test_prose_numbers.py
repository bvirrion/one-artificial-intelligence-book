"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/03-metrics-for-language-models.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/03-metrics-for-language-models"

CLAIMS = [
    ("match the document exactly 59 times", "s01_five_scores", "mean score 0.492  passed 59/120"),
    ("the same replies score 0.843, and 113 of them", "s01_five_scores", "mean score 0.843  passed 113/120"),
    ("passes one more reply, \\emph{forth role spent spent}", "s01_five_scores", "contains                     mean score 0.500  passed 60/120"),
    ("The five replies that token F1 passes at 1.0", "s01_five_scores", "token_f1>=1.0                mean score 0.843  passed 64/120"),
    ("including $-25$ against 25, 10\\,\\% against 10", "s02_normalise", "'-25' vs '25'     ->     '25' '25'     match"),
    ("75 targets of 1\\,200 normalise to nothing", "s03_forgiven", "targets that normalise to nothing: 75 of 1200"),
    ("always answers ``the'' scores 0.062", "s03_forgiven", "always-the  exact 0.000  normalised 0.062"),
    ("B scores 0.987 either way", "s03_forgiven", "B           exact 0.987  normalised 0.987"),
    ("precision 0.50 and recall 0.33", "s04_f1", "precision 0.50  recall 0.33  F1 0.40"),
    ("lakes lakes lakes} gets 0.57", "s04_f1", "precision 0.50  recall 0.67  F1 0.57"),
    ("the reordering gets 1.00", "s04_f1", "precision 1.00  recall 1.00  F1 1.00"),
    ("BLEU is 0.830 with unigrams, 0.728 with bigrams, 0.656 with trigrams", "s05_bleu", "up to 3: 0.656"),
    ("exactly 0 with 4-grams", "s05_bleu", "BLEU with n-grams up to 4: 0.000"),
    ("Ten replies of 120 have four words or more", "s05_bleu", "replies of four words or more: 10 of 120"),
    ("The fluent wrong reply scores 0.841", "s06_bleu_blind", "is 86'   BLEU 0.841  right: False"),
    ("By likelihood B picks the right plural on 0.888", "s07_likelihood", "total log-probability: 0.888"),
    ("writing it, it gets 0.710", "s07_likelihood", "exact match:                  0.710"),
    ("The three rules give 0.888, 0.890 and 0.892", "s08_length", "per character  right 0.892"),
    ("pick differently on 9 items of 600", "s08_length", "pick differently: 9 of 600"),
    ("0.154 of the samples are right", "s09_passk", "sampled replies right: 0.154"),
    ("pass@20 is 0.550 by the estimator and 0.500 by the plug-in", "s09_passk",
     "k 20  pass@k estimator 0.550  plug-in 1-(1-c/n)^k 0.500"),
    ("the estimator gives 0.386 and the plug-in 0.323, against 0.387", "s10_few_samples",
     " 5 samples per task: estimator 0.386  plug-in 0.323"),
    ("from ten samples 0.356", "s10_few_samples", "10 samples per task: estimator 0.388  plug-in 0.356"),
    ("A leads by the micro average, 0.935 to 0.928", "s11_micro_macro", "A  micro 0.935  macro 0.835"),
    ("B leads by the macro average, 0.848 to 0.835", "s11_micro_macro", "B  micro 0.928  macro 0.848"),
    ("then reaches 0.155 at 700 and 0.388 at 1\\,500", "s12_jump", "updates 1500  exact match 0.388"),
    ("from 0.218 at 100 updates to 0.754 at 1\\,400", "s12_jump", "updates 1400  exact match 0.375  digits right 0.754"),
    ("from 0.218 to 0.342 by 500 updates", "s12_jump", "updates  500  exact match 0.003  digits right 0.342"),
    ("rises from $-1.695$ to $-0.511$ per token at 1\\,300 updates", "s13_smooth",
     "updates 1300  exact 0.367  digits^4.58 0.244  log-prob of the right answer per token -0.511"),
    ("($-0.525$ at 1\\,600)", "s13_smooth",
     "updates 1600  exact 0.362  digits^4.58 0.238  log-prob of the right answer per token -0.525"),
    ("Exact match puts 1\\,500 ahead by 0.013, $p = 0.629$", "s14_choose", "0.013 [-0.038, 0.063]  p 0.629"),
    ("digits right puts 1\\,400 ahead by 0.028, $p = 0.003$", "s14_choose", "-0.028 [-0.047, -0.010]  p 0.003"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.888 - 0.710, 2) == 0.18 and "eighteen points apart" in TEX
    assert round(0.5 ** 4.58, 2) == 0.04 and round(0.9 ** 4.58, 2) == 0.62
    assert round(1.96 * (0.155 * 0.845 / 400) ** 0.5, 3) == 0.035 and "$0.155 \\pm 0.035$" in TEX
    assert round(0.155 * 400) == 62 and round(0.606 / 0.342, 1) == 1.8


def test_figure_data_matches_the_outputs():
    rows = {r.split(",")[0]: r.split(",")[1:] for r in (FIG / "jump.csv").read_text().splitlines()[1:]}
    assert len(rows) == 30 and rows["700"][:2] == ["0.1550", "0.6059"] and rows["1400"][1] == "0.7536"
    assert rows["3000"][:2] == ["0.7550", "0.9346"] and "exact match is 0.755 and digits right 0.935" in TEX
    gap = {k: float(v[0]) - float(v[2]) for k, v in rows.items()}
    assert max(gap, key=gap.get) == "2300" and round(max(gap.values()), 2) == 0.20
    assert "by up to 20 points, at 2\\,300 updates" in TEX
    pk = [r.split(",") for r in (FIG / "passk.csv").read_text().splitlines()[1:]]
    assert pk[4][1:] == ["0.3866", "0.3708", "0.3230"] and pk[19][1:3] == ["0.5500", "0.5004"]
    gr = (FIG / "graders.csv").read_text()
    assert "3,F1 = 1,0.5333,0.8435" in gr and "4,F1 >= 0.5,0.9417,0.8435" in gr
