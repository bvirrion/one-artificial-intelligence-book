"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the
number is in the output."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = (ROOT / "parts/production-ml/17-sequence-models-for-recommendation.tex")
TEX = " ".join(TEX.read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/production-ml/17-sequence-models-for-recommendation"

CLAIMS = [
    ("29\\,911 sessions before day 90 to train on, 1\\,949 after to test", "s01_sessions",
     "29,911 sessions before day 90 to train on, 1,949 after to test"),
    ("1\\,852 test sessions whose items all appeared in training", "s01_sessions",
     "1,852 test sessions whose items all appeared in training"),
    ("the next in a series 8.4\\,\\% of the time, the last item's complement 8.7\\,\\%, the "
     "same item again 10.9\\,\\%, and a draw from taste 71.9\\,\\%", "s01_sessions",
     "next in a series 8.4%, the last item's complement 8.7%,\n  the same again 10.9%, "
     "a draw from taste 71.9%"),
    ("the best sellers 0.1668 and 0.0881; the factorisation, folded in, 0.1798 and 0.1157",
     "s02_mf_baseline", "best sellers                     0.1668       0.0881\n"
     "factorisation, folded in         0.1798       0.1157"),
    ("item transitions 0.4125 and 0.3241", "s03_transitions",
     "item transitions                 0.4125       0.3241"),
    ("144\\,589 of 4\\,000\\,000", "s03_transitions",
     "pairs seen in training: 144,589 of 4,000,000"),
    ("1\\,964 items seen in training and 10 categories: 1\\,975 tokens", "s04_tokens",
     "padding, 1,964 items seen in training, 10 categories: 1,975 tokens"),
    ("97 of the 1\\,949 test sessions hold an item without a token", "s04_tokens",
     "test sessions with an item without a token: 97 of 1,949"),
    ("Item embeddings 126\\,400, position embeddings 704, two transformer blocks 99\\,456, "
     "output layer 126\\,400: 353\\,088 in all", "s05_model",
     "item embeddings          126,400\nposition embeddings          704\n"
     "two transformer blocks    99,456\noutput layer             126,400\n"
     "in all                   353,088"),
    ("$d = 64$, 2 heads, 2 blocks, positions 0 to 10", "s05_model",
     "d = 64, 2 heads, 2 blocks, positions 0 to 10"),
    ("Training loss by epoch: 5.846, 5.055, 4.903, 4.822, 4.763, 4.717", "s06_train",
     "training loss by epoch: 5.846, 5.055, 4.903, 4.822, 4.763, 4.717"),
    ("transformer 0.4217 and 0.3237", "s06_train",
     "transformer                      0.4217       0.3237"),
    ("without the mask: 3.725, 0.679, 0.500, 0.460, 0.431, 0.409", "s07_no_mask",
     "without the mask: 3.725, 0.679, 0.500, 0.460, 0.431, 0.409"),
    ("masked 0.4217, unmasked 0.3612", "s07_no_mask", "masked 0.4217, unmasked 0.3612"),
    ("reaches 0.409 nats after six epochs", "s07_no_mask", "0.431, 0.409"),
    ("for 159 series, 164 complement and 1\\,338 taste histories", "s08_attention",
     "taste      1338    2"),
    ("Recall at 10 with the last 1, 2, 3, 5, 8 or 11 items kept. Factorisation: 0.1479, "
     "0.1566, 0.1582, 0.1577, 0.1679, 0.1798", "s09_length",
     "   1          0.1479        0.4125                   0.4055     0.3585"),
    ("Transformer, right padding: 0.4055, 0.4104, 0.4077, 0.4163, 0.4222, 0.4217",
     "s09_length", "   8          0.1679        0.4125                   0.4222     0.4190"),
    ("Transformer, left padding: 0.3585, 0.3742, 0.3877, 0.4104, 0.4190, 0.4217",
     "s09_length", "  11          0.1798        0.4125                   0.4217     0.4217"),
    ("0.3585 padded on the left against 0.4055 padded on the right", "s09_length",
     "0.4055     0.3585"),
    ("97 test sessions hold an item with no token, such as item 112", "s10_new_items",
     "97 test sessions hold an item with no token, such as item 112"),
    ("\\texttt{IndexError: index out of range in self}", "s10_new_items",
     "IndexError: index out of range in self"),
    ("transitions 0.3608, the transformer with the new items dropped 0.4021, the fallback "
     "model with them as their category 0.4021", "s11_fallback",
     "  transitions                                      0.3608\n"
     "  transformer, items without a token dropped       0.4021\n"
     "  fallback model, those items as their category    0.4021"),
    ("On the other test sessions: transformer 0.4217, fallback model 0.4298", "s11_fallback",
     "on the other test sessions: transformer 0.4217, fallback model 0.4298"),
    ("Series (159 sessions): 0.0126, 0.9937, 0.9937, 0.9937", "s12_compare",
     "series           159        0.0126        0.9937        0.9937        0.9937"),
    ("Complement (164): 0.0061, 1.0000, 1.0000, 1.0000", "s12_compare",
     "complement       164        0.0061        1.0000        1.0000        1.0000"),
    ("Repeat (191): 0.3979, 0.9791, 0.9581, 0.8848", "s12_compare",
     "repeat           191        0.3979        0.9791        0.9581        0.8848"),
    ("Taste (1\\,338): 0.1898, 0.1906, 0.2085, 0.2167", "s12_compare",
     "taste           1338        0.1898        0.1906        0.2085        0.2167"),
    ("All 1\\,852: 0.1798, 0.4125, 0.4233, 0.4217", "s12_compare",
     "all             1852        0.1798        0.4125        0.4233        0.4217"),
    ("the blend with $w = 0.2$", "s12_compare", "blend, w = 0.2"),
    ("the counts win, 0.9791 to 0.8848", "s12_compare", "0.9791        0.9581        0.8848"),
]

ARITHMETIC = [
    ("beats the best sellers by 1.3 points of recall", round(100 * (0.1798 - 0.1668), 1) == 1.3),
    ("The other 28\\,\\% are fixed by the last item alone", round(8.4 + 8.7 + 10.9) == 28),
    ("Thirty-six items of the catalogue never appeared", 2_000 - 1_964 == 36),
    ("Seven parameters in ten are the two item tables",
     round(10 * 2 * 126_400 / 353_088) == 7),
    ("the blocks that read the order hold 28\\,\\%", round(100 * 99_456 / 353_088) == 28),
    ("128 million parameters in its tables", 2 * 1_000_000 * 64 == 128_000_000),
    ("passes the counts by 0.9 of a point", round(100 * (0.4217 - 0.4125), 1) == 0.9),
    ("$\\sqrt{0.42 \\times 0.58/1852} = 0.011$", round(math.sqrt(0.42 * 0.58 / 1852), 3) == 0.011),
    ("a perplexity of about 112 items", round(math.exp(4.717)) == 112),
    ("a perplexity of 1.5", round(math.exp(0.409), 1) == 1.5),
    ("it loses 4.7 points on one item", round(100 * (0.4055 - 0.3585), 1) == 4.7),
    ("within a point of them from one item on and passes them from five",
     all(0.4125 - r < 0.01 for r in (0.4055, 0.4104, 0.4077)) and 0.4163 > 0.4125),
    ("by eight tenths of a point", round(100 * (0.4298 - 0.4217), 1) == 0.8),
    ("ahead of the transformer overall by 0.16 of a point",
     round(100 * (0.4233 - 0.4217), 2) == 0.16),
    ("which add 1.6 points of recall overall", round(100 * (0.4217 - 0.4055), 1) == 1.6),
    ("nearly a fifth of the others", 0.17 < 0.1906 < 0.2),
    ("a fifth of it on the first position", 0.19 <= 0.23 and 0.19 >= 0.18),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


@pytest.mark.parametrize(("phrase", "ok"), ARITHMETIC)
def test_arithmetic(phrase, ok):
    assert phrase in TEX and ok, phrase


def test_figures_match_the_outputs():
    with open(FIG / "length.csv", encoding="utf8") as f:
        rows = {int(r["kept"]): r for r in csv.DictReader(f)}
    assert sorted(rows) == [1, 2, 3, 5, 8, 11]
    assert rows[1]["right"] == "0.4055" and rows[1]["left"] == "0.3585"
    assert all(r["transitions"] == "0.4125" for r in rows.values())
    with open(FIG / "attention.csv", encoding="utf8") as f:
        att = list(csv.DictReader(f))
    assert len(att) == 11 and list(att[0]) == ["lag", "series", "complement", "taste"]
    assert att[0]["series"] == "0.01" and att[10]["series"] == "0.23"
    for kind in ("series", "complement", "taste"):  # block 2: least on lag 0, most on lag 10
        w = [float(r[kind]) for r in att]
        assert w.index(min(w)) == 0 and w.index(max(w)) == 10
        assert abs(sum(w) - 1) < 0.03  # rounded to two decimals
