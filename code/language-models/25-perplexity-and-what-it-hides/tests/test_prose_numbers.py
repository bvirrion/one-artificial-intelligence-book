"""Each number the chapter's prose quotes from a step: the phrase is in the text, and the
number is in the output. The steps read cached runs; their digits are the laptop's, so the
checks against outputs are `reference`. Step times are quoted from the captures named in
MEASURED.txt and checked as phrases only."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/language-models/25-perplexity-and-what-it-hides.tex").read_text("utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/language-models/25-perplexity-and-what-it-hides"

CLAIMS = [
    ("the character bigram scores 2.503, below the base model's 2.518", "s01_bits",
     "character bigram  character            2.503               3.611"),
    ("It needs 3.611 bits for each character, the base model 1.828", "s01_bits",
     "base              token                2.518               1.828"),
    ("each token of ours carries 1.987 on average", "s01_bits", "1.987 characters per token"),
    ("Eleven letters in 23 bits; the bound is 22.44.", "s02_coder_toy", "11 symbols -> 23 bits"),
    ("Eleven letters in 23 bits; the bound is 22.44.", "s02_coder_toy",
     "the message's probability: 22.44 bits"),
    ("after four letters it is 0.006830 wide", "s02_coder_toy", "width 0.006830"),
    ("the coder writes 350\\,696 bits against a bound of 350\\,695.2", "s03_roundtrip",
     "100,000   43,837   350696    350695.2"),
    ("within 1.4 bits of the bound at every length", "s03_roundtrip", "3454.7        1.34"),
    ("costs exactly its 16 bits each time, plus two", "s03_roundtrip",
     "2,000 times: 32002 bits, decoded right True"),
    ("The bigram coder writes 4\\,665 bytes, 2.688 bits per character, below xz's 5\\,892",
     "s04_ngram_coder", "bigram coder     4,665 bytes  2.688"),
    ("on microbiomes, 13\\,882 characters", "s04_ngram_coder", "13,882 characters"),
    ("The base model writes the chapter in 3\\,417 bytes, 1.969 bits per character, and the "
     "small model in 3\\,922", "s05_model_coder", "base: 3,417 bytes, 1.969 bits per character"),
    ("and the small model in 3\\,922", "s05_model_coder", "small: 3,922 bytes"),
    ("the base model at 16 bits a number is 1\\,885\\,696 bytes", "s05_model_coder",
     "the weights at 16 bits: 1,885,696 bytes"),
    ("0.58 of xz", "s05_model_coder", "0.58 of xz"),
    ("The probabilities agree to $1.7 \\times 10^{-6}$, and that is enough: at 6 of the first "
     "window's 127 positions", "s06_float_drift",
     "largest probability difference 1.7e-06; counts differ at 6 positions"),
    ("the decoded text is wrong from its eighth token", "s06_float_drift",
     "the first wrong one is token 7"),
    ("thirty-eight trillion} became \\emph{thousands of streams}", "s06_float_drift",
     "decoded: 'You carry about thousands of streams"),
    ("in 49 laptop seconds", "s07_fix", "laptop 49 s"),
    ("the 6\\,750 tokens come back exactly", "s07_fix", "decoded text equals the chapter: True"),
    ("3\\,215\\,068 of the 3\\,710\\,719 tokens", "s08_two_models",
     "3,215,068 of 3,710,719 training tokens"),
    ("The generalist after 4\\,437 steps scores 2.9499, the specialist 2.9494", "s08_two_models",
     "generalist, 4,437 steps, 2.9499; specialist 2.9494"),
    ("the specialist scores 3.544 on biology against 3.270", "s08_two_models",
     "biology          3.270       3.544"),
    ("between 0.021 (chemistry) and 0.069 (math)", "s08_two_models",
     "chemistry        3.034       3.013"),
    ("between 0.021 (chemistry) and 0.069 (math)", "s08_two_models",
     "math             2.806       2.737"),
    ("The 16 commonest tokens cost 2.120 under the generalist and the rarest 3.785",
     "s09_slices", "16 most common (0.26)        2.120"),
    ("The 16 commonest tokens cost 2.120 under the generalist and the rarest 3.785",
     "s09_slices", "the rest (0.22)              3.785"),
    ("cost 3.331 under the generalist, more than the first ten of a window cut anywhere, 3.091",
     "s10_cold_prompts", "first 10 tokens of a document           3.331"),
    ("cost 3.331 under the generalist, more than the first ten of a window cut anywhere, 3.091",
     "s10_cold_prompts", "first 10 of a window cut anywhere       3.091"),
    ("the base model pays 2.839 there, against 2.788", "s10_cold_prompts",
     "3.331       3.305       2.839"),
    ("With 133 documents", "s10_cold_prompts", "133 validation documents"),
    ("back-off scores 2.277 and the base model 2.510; deduplicated, the order reverses, 2.520 "
     "against 2.563", "s11_contamination", "as built                     51,486   2.510     2.277"),
    ("deduplicated, the order reverses, 2.520 against 2.563", "s11_contamination",
     "deduplicated                 25,241   2.520     2.563"),
    ("on the 100 paragraphs it has seen it scores 2.002", "s11_contamination",
     "the paragraphs seen          26,245   2.497     2.002"),
    ("200 paragraphs of the corpus's chapters drawn half from validation documents and half from"
     " training ones", "s11_contamination",
     "a test slice of 200 paragraphs; found in the training text: 100"),
    ("3.270 against 3.544, and on the biology chapter, 2.277 against 2.483 bits per character",
     "s12_report", "held-out chapter, bits per character          2.277       2.483       1.969"),
]


@pytest.mark.reference
@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    text = TEX.replace("\\texttt{xz}", "xz")
    assert phrase in text, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


@pytest.mark.reference
def test_charts():
    sizes = {r["name"]: r["bits"] for r in csv.DictReader(open(FIG / "sizes.csv"))}
    assert sizes == {"gzip -9": "3.482", "xz -9e": "3.395", "bigram coder": "2.688",
                     "small": "2.260", "base": "1.969"}
    rows = list(csv.DictReader(open(FIG / "domains.csv")))
    assert [(r["domain"], r["generalist"], r["specialist"]) for r in rows][2] == (
        "biology", "3.270", "3.544")
    intervals = list(csv.DictReader(open(FIG / "intervals.csv")))
    assert len(intervals) == 20 and sum(r["chosen"] == "1" for r in intervals) == 4


def test_derived_numbers():
    assert round(3.544 - 3.270, 3) == 0.274 and round(3.034 - 3.013, 3) == 0.021
    assert round(2.806 - 2.737, 3) == 0.069 and round(2.510 - 2.277, 3) == 0.233
    assert round((3417 + 1885696) / 13882 * 100) == 13608 and round(5892 / 13882 * 100) == 42
    assert round(1885696 / 3417, -1) == 550 and round(3417 / 13882 * 100, 1) == 24.6
    assert round(1330 / 405583 * 100, 1) == 0.3 and round(3.934 - 2.924, 2) == 1.01
    for phrase in ("about 550 times the compressed chapter", "13\\,608\\,\\%",
                   "against xz's 42\\,\\%", "beats the transformer by 0.233 nats",
                   "0.3\\,\\% of the validation text", "24.6\\,\\% raw"):
        assert phrase in TEX.replace("\\texttt{xz}", "xz"), phrase
