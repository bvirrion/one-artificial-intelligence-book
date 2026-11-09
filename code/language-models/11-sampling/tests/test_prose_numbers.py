"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/language-models/11-sampling.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/11-sampling"

CLAIMS = [
    ("Eleven of twenty continuations fall into an exact loop", "s02_greedy", "11 of 20 greedy continuations end in a loop"),
    ("some after six tokens", "s02_greedy", "onsets  [6, 7, 20"),
    ("171\\,264 parameters", "s01_frozen", "d=64 h=2 N=2 T=64  171,264 parameters"),
    ("starting from 6 to 69 tokens in, with periods of 7, 9 and 15 tokens", "s02_greedy",
     "periods [7, 7, 7, 7, 7, 9, 9, 15, 15, 15, 15]"),
    ("0.14 at the first repetition, 0.13 at the sixth", "s03_feedback", "this phrase  0.14  0.13  0.13  0.14  0.14  0.13"),
    ("0.17 and 0.16 over twenty phrases", "s03_feedback", "20 phrases   0.17  0.16  0.16  0.16  0.16  0.16"),
    ("17.8 at temperature 1", "s04_temperature", "1.00     2.88       17.8"),
    ("3.8 at 0.5 and 120 at 2", "s04_temperature", "2.00     4.79      119.8"),
    ("2.88 nats on average", "s04_temperature", "1.00     2.88"),
    ("528 infinite logits, a softmax of 528", "s05_zero", "softmax: 528 nan of 528"),
    ("hold 70\\,\\% of the mass at the median position, and as little as 26\\,\\%", "s06_top_k",
     "mass kept: lowest 0.26  10% 0.47  median 0.70  90% 0.95"),
    ("forty hold 93\\,\\% at the median", "s06_top_k", "mass kept: lowest 0.65  10% 0.82  median 0.93  90% 0.99"),
    ("holds 32 tokens at the median position, from 1 to 125", "s07_top_p",
     "top-p 0.9: tokens kept  lowest 1  10% 5  median 32  90% 59  most 125"),
    ("every one keeps less than $p$, and 11 are emptied", "s08_top_p_bug", "top-p 0.9: 11 rows emptied, 1000 below 0.9"),
    ("keeps two tokens of four and none of four", "s08_top_p_bug", "kept: [[1, 1, 0, 0], [0, 0, 0, 0]]"),
    ("Greedy: 11 loops and a repeat rate of 0.668", "s09_metrics", "greedy              11   0.668"),
    ("The real text repeats 3.2\\,\\% of its four-token sequences, has 14.1\\,\\% distinct tokens, a log-probability of "
     "$-2.79$ and a back-off loss of 2.60", "s09_metrics", "validation text      0   0.032     0.141     -2.79      2.60"),
    ("4.5\\,\\% repeats remain", "s09_metrics", "temperature 0.5      0   0.045"),
    ("top-p 0.9 has exactly the real text's 14.1\\,\\%", "s09_metrics", "top-p 0.9            0   0.002     0.141"),
    ("Greedy text has a mean log-probability of $-1.54$", "s09_metrics", "greedy              11   0.668     0.033     -1.54"),
    ("the sample's log-probability is $-3.00$", "s09_metrics", "temperature 1        0   0.000     0.150     -3.00      3.74"),
    ("scores the temperature-1 sample at 3.74", "s09_metrics", "-3.00      3.74"),
    ("the repeat rate falls from 0.668 to 0.009", "s10_penalty", "greedy, 1.2          0   0.009"),
    ("$-1$ becomes $-0.83$ and $-3$ becomes $-2.5$", "s11_penalty_sign", "tensor([[ 1.6667, -0.8333, -2.5000]])"),
    ("loops on 19 prompts of 20 with a repeat rate of 0.84", "s11_penalty_sign", "lowered, greedy, 1.2      19   0.842"),
    ("more probable than the real one for all 20 prompts", "s12_likelihood",
     "greedy text more probable than the real text: 20 of 20 prompts"),
    ("first choice 32.9\\,\\% of the time", "s12_likelihood", "rank   1 to   1:  32.9%"),
    ("outside the 0.9 nucleus 9.5\\,\\%", "s12_likelihood", "outside the top-p 0.9 nucleus: 9.5%"),
    ("5.0\\,\\% outside the 0.95 one", "s12_likelihood", "outside the top-p 0.95 nucleus: 5.0%"),
    ("of 4\\,096 real tokens", "s12_likelihood", "4,096 real tokens"),
    ("fails at length 65", "s13_context_crop", "IndexError at length 65: index out of range in self"),
    ("three rows stop after 47, 23 and 56 tokens", "s14_generate", " 23 tokens: "),
    ("Row 13 alone differs from row 13 in a batch", "s14_generate", "row 13 alone equals row 13 in the batch: False"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    ranks = (OUT / "s12_likelihood.txt").read_text(encoding="utf8")
    assert "rank  41 to 100:   7.3%" in ranks and "rank 101 to 528:   1.7%" in ranks and "outside its top 40 9.0\\,\\%" in TEX
    generate = (OUT / "s14_generate.txt").read_text(encoding="utf8")
    assert " 47 tokens: " in generate and " 56 tokens: " in generate and "100 tokens: " in generate
    assert generate.count("same as ours: True") == 5 and "defaults same as lab.trainer.sample: True" in generate


def test_figure_numbers():
    real = next(csv.DictReader(open(FIG / "temperature_real.csv")))
    assert (round(float(real["model"]), 2), round(float(real["backoff"]), 2)) == (2.79, 2.60)
    assert "Real text scores 2.79 and 2.60" in TEX
    cuts = next(csv.DictReader(open(FIG / "dist_cuts.csv")))
    assert int(cuts["nucleus"]) == 9 and "on 9 tokens and on 10" in TEX
    rows = {float(r["t"]): float(r["backoff"]) for r in csv.DictReader(open(FIG / "temperature.csv"))}
    assert rows[0.6] < 2.60 < rows[0.7] and "back-off curve near 0.65" in TEX
    model = {float(r["t"]): float(r["model"]) for r in csv.DictReader(open(FIG / "temperature.csv"))}
    assert model[0.25] < model[0.0] and model[0.9] < 2.788 < model[1.0]
