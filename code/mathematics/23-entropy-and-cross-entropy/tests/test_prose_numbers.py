"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/23-entropy-and-cross-entropy.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("nearly 20 for one ticket in a million", "s01_surprise", "surprise 19.932 bits"),
    ("Two independent coins both landing heads have probability $\\frac 14$ and surprise 2", "s01_surprise",
     "2.000 bits, which is 1 + 1"),
    ("1 bit for a coin, 2.585 for a die", "s02_entropy", "fair die: 2.5850 bits"),
    ("A loaded die that shows six half the time carries 2.161 bits", "s02_entropy", "loaded die: 2.1610 bits"),
    ("A fair coin now carries 0.6931", "s03_units", "fair coin: 0.6931 bits"),
    ("the answer is 1 bit", "s04_zero", "xlogy: 1.0"),
    ("50 symbols, 4.2776 bits each. With capitals: 76 symbols, 4.3558 bits", "s05_corpus",
     "lower-cased: 50 symbols, entropy 4.2776"),
    ("50 symbols, 4.2776 bits each. With capitals: 76 symbols, 4.3558 bits", "s05_corpus",
     "case kept: 76 symbols, entropy 4.3558"),
    ("Fifty equally likely symbols would need 5.64 bits each", "s05_corpus", "against 5.6439 for 50"),
    ("The space gets 3 bits. The rarest characters", "s06_huffman", "' '  p = 0.165917   code 111"),
    ("get 15", "s06_huffman", "'='  p = 0.000010   code 010001101000010"),
    ("4.3049 bits per character against an entropy of 4.2776", "s07_bound",
     "entropy H = 4.2776   mean code length = 4.3049"),
    ("The text shrinks from 2.4 million bits to 1.29 million", "s07_bound", "2400000 bits as bytes, 1291464 bits coded"),
    ("The round trip is exact", "s07_bound", "decoded text equals the original: True"),
    ("costs 4.5826 bits per prose character", "s08_wrong_code", "code built on Python: 4.5826"),
    ("against $H(p, q) = 4.5458$", "s08_wrong_code", "H(p, q) = 4.5458"),
    ("$H(p, q) = 4.5458$ but $H(q, p) = 5.1596$", "s09_swapped", "H(q, p) = 5.1596"),
    ("Since $H(q) = 4.6113$", "s09_swapped", "H(q) = 4.6113"),
    ("The frequency table scores 2.3940 nats", "s10_bigram", "own text: 2.3940 nats = 3.4539 bits"),
    ("from 4.28 bits to 3.45", "s10_bigram", "3.4539 bits"),
    ("The whole lower-cased file has 53 different characters", "s10_bigram", "53 symbols"),
    ("one number, 2.394043", "s11_likelihood", "H(pairs, q) by counts = 2.394043"),
    ("$\\ln 53 = 3.9703$ nats", "s11_likelihood", "uniform: loss 3.9703 nats"),
    ("Character frequencies alone bring it to 2.9650 nats", "s11_likelihood", "character frequencies: loss 2.9650"),
    ("$\\ln 512 = 6.2383$", "s11_likelihood", "ln 512 = 6.2383"),
    ("55 pairs in the held-out text never occurred in training", "s12_unseen", "never seen in training: 55 of 49999"),
    ("On the other 49\\,944 the loss is 2.3961", "s12_unseen", "other pairs: 2.3961 nats"),
    ("$\\alpha = 0.1$ is best here", "s13_smoothed", "alpha = 0.1   : train 2.3946   held-out 2.4032"),
    ("One accuracy, 0.2727, and three cross-entropies from 2.40 to 6.23", "s14_accuracy",
     "99% on the best guess: accuracy 0.2727   cross-entropy 6.2259"),
    ("its loss is 2.80", "s14_accuracy", "half uniform: accuracy 0.2727   cross-entropy 2.8007"),
    ("\\emph{of}, \\emph{red}", "s15_shannon", "re dan red op of youn"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
