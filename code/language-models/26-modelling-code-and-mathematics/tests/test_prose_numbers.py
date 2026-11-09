"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the
number is in the output. The steps read cached runs; their digits are the laptop's, so the
checks against outputs are `reference`. Training times are quoted from s04, named in
MEASURED.txt, and checked as phrases only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/language-models/26-modelling-code-and-mathematics.tex").read_text("utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/26-modelling-code-and-mathematics"

CLAIMS = [
    ("its validation loss falls to 1.98 nats per token, a full nat below its 2.92 on prose",
     "s04_train", "code, prose merges       1.983"),
    ("its validation loss falls to 1.98 nats per token, a full nat below its 2.92 on prose",
     "s04_train", "small, prose             2.924"),
    ("finish 128 functions from their signatures: 7 of them parse", "s05_score",
     "parse 0.055"),
    ("215 validation functions", "s01_corpus", "parse alone: 215"),
    ("cuts code into 1.356 characters per token, against 1.987 on prose", "s01_corpus",
     "149,901 tokens, 1.356 characters per token"),
    ("cuts code into 1.356 characters per token, against 1.987 on prose", "s01_corpus",
     "validation prose: 1.987"),
    ("cut the validation code into 114\\,239 tokens instead of 149\\,901", "s02_retrain_tok",
     "code merges: 114,239 tokens, 1.780"),
    ("The code merges spend 9 of their 256 merges on whitespace", "s02_retrain_tok",
     "only whitespace: 9 of 256"),
    ("3\\,842 whitespace runs with a newline, of only 30 kinds: 4.86 tokens each under prose "
     "merges, 1.05 under code merges", "s03_indent",
     "3,842 whitespace runs with a newline, 30 different ones"),
    ("4.86 tokens each under prose merges, 1.05 under code merges", "s03_indent",
     "prose merges: 4.86 tokens per run"),
    ("4.86 tokens each under prose merges, 1.05 under code merges", "s03_indent",
     "code merges: 1.05 tokens per run"),
    ("1\\,011 words come in both forms", "s03_indent", "1,011 come in both forms"),
    ("0.111 of the word pieces follow an indent", "s03_indent", "indent 0.111"),
    ("Trained in 112 and 182 laptop seconds", "s04_train", "trained in 112 laptop seconds"),
    ("Per token, the code model with prose merges scores 1.983 and the one with code merges "
     "2.516; per character, 2.109 and 2.040 bits, both below the prose model's 2.122",
     "s04_train", "code, code merges        2.516        1.780      2.040"),
    ("2.109 and 2.040 bits", "s04_train", "1.983        1.356      2.109"),
    ("prose model's 2.122", "s04_train", "2.924        1.987      2.122"),
    ("saw their training text 3.8 and 5.2 times over, where the prose model saw its once and a "
     "third", "s04_train", "3.84"),
    ("saw their training text 3.8 and 5.2 times over", "s04_train", "5.17"),
    ("The step measures it at $4.60 \\times 10^{-6}$ a draw", "s05_score",
     "4.60e-06 a draw"),
    ("id 515, which the decoder looks up and does not find", "s05_score", "KeyError 515"),
    ("Parse rates of 0.055 and 0.102; 0.656 and 0.836 of the samples end", "s06_loss_vs_parse",
     "prose       2.109  0.055  0.656     0.133"),
    ("Parse rates of 0.055 and 0.102; 0.656 and 0.836 of the samples end", "s06_loss_vs_parse",
     "code        2.040  0.102  0.836     0.203"),
    ("a docstring opened and never closed, 48 times", "s06_loss_vs_parse",
     "   48  unterminated triple-quoted string literal"),
    ("with the pooled error of 0.497 it predicts 0.154 for the shortest targets",
     "s07_short_targets", "per-token error with the true text before: 0.497"),
    ("0.551 for targets of one to three tokens", "s07_short_targets",
     "1 to  3        69  0.551   0.826          0.154"),
    ("0.095 of the longest are exact", "s07_short_targets",
     "21 to 31       116  0.095   0.362          0.000"),
    ("under 0.05 from eleven tokens on", "s07_short_targets", "11 to 15        64  0.047"),
    ("the model gets 8 of 100 one-digit sums right", "s08_digits",
     "     1  0.080         0.670             0.080"),
    ("is right 0.080 to 0.110 of the time", "s08_digits",
     "     2  0.025         0.590             0.110"),
    ("0.955 and 1.000 at one digit, 0.450 and 0.505 at five", "s09_token_digits",
     "padded     1  0.955 0.760 0.680 0.570 0.450         0.930"),
    ("0.955 and 1.000 at one digit, 0.450 and 0.505 at five", "s09_token_digits",
     "padded     2  1.000 0.820 0.730 0.645 0.505         0.942"),
    ("0.160 at most at two", "s09_token_digits", "pairs      2  0.945 0.160"),
    ("Its digits are right 0.930 and 0.942 of the time", "s09_token_digits", "0.942"),
    ("Of the small model's samples that end, 0.470 balance both dollars and braces; of the base "
     "model's, 0.811", "s10_latex", "ended 0.648, dollars 0.554, braces 0.807, both 0.470"),
    ("of the base model's, 0.811", "s10_latex",
     "ended 0.703, dollars 0.900, braces 0.889, both 0.811"),
    ("one of 128 paragraphs", "s10_latex", "128 mathematics paragraphs"),
    ("the parse rate peaks at 0.203 at temperature 0.5", "s11_temperature",
     "        0.5  0.203  0.914     0.352       0.145"),
    ("Exact lines are best greedy, 0.168, and fall to 0.040 at 1.2", "s11_temperature",
     "        0.0  0.000  0.219     0.859       0.168"),
    ("fall to 0.040 at 1.2", "s11_temperature", "        1.2  0.055  0.844     0.172       0.040"),
    ("Rare words already in the window are right 0.400 of the time, rare words not in it 0.649",
     "s12_copy", "rare   in the window   115  right 0.400"),
    ("rare words not in it 0.649", "s12_copy", "rare   not in it       575  right 0.649"),
    ("All 14 exact lines longer than ten tokens are in the training text word for word",
     "s12_copy", "exact lines longer than 10 tokens: 14; found word for word in the training "
     "text: 14"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    rows = list(csv.DictReader(open(FIG / "lengths.csv")))
    assert [r["exact"] for r in rows] == ["0.551", "0.233", "0.140", "0.047", "0.000", "0.095"]
    digits = list(csv.DictReader(open(FIG / "digits.csv")))
    assert digits[4]["padded1"] == "0.450" and digits[0]["plain1"] == "0.080"
    corpora = {r["name"]: r for r in csv.DictReader(open(FIG / "corpora.csv"))}
    assert corpora["prose"]["passed"] == "0.305"
    assert corpora["code (code merges)"]["passed"] == "0.102"


def test_derived_numbers():
    assert round(1 - 114239 / 149901, 3) == 0.238 and round(64 * 1.356) == 87
    assert round(64 * 1.780) == 114 and round(0.055 * 128) == 7
    assert round(1 - (1 - 4.6e-6) ** 32768, 2) == 0.14 and 128 * 256 == 32768
    assert 0.9**7 < 0.5 < 0.9**6
    assert round(3_072_000 / 21, -3) == 146_000 and 3_072_000 // 12 == 256_000
    assert round(942848 / 171264, 1) == 5.5 and round(11264000 / 5120000, 1) == 2.2
    for phrase in ("23.8\\,\\% fewer tokens", "holds 87 characters", "holds 114",
                   "\\approx 0.14$, and this run did", "32\\,768 draws", "256\\,000 against 146\\,000",
                   "5.5 times the parameters", "0.648 and 0.703",
                   "0.554 of its finished paragraphs close every formula they open, against 0.900"):
        assert phrase in TEX, phrase
