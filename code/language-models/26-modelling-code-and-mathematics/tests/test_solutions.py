"""The solutions' numbers, recomputed by exercises/answers.py: from formulas where no model
is needed, and from the cached runs (`reference`) where one is. Laptop seconds are checked
only as phrases."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import answers  # noqa: E402

RAW = (ROOT / "parts/language-models/solutions/26-modelling-code-and-mathematics.tex"
       ).read_text("utf8")
SOL = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def printed(capsys, name):
    getattr(answers, name)()
    return capsys.readouterr().out


def test_formulas(capsys):
    out = printed(capsys, "units")
    assert "prose merges: 2.110 bits/char, a window of 64 tokens holds 86.8" in out
    assert "code merges: 2.039 bits/char, a window of 64 tokens holds 113.9" in out
    assert "0.238 fewer tokens" in out
    out = printed(capsys, "estimator")
    assert "k=5: unbiased 0.6009 (binomials 0.6009), 1-(1-p)^k 0.5563" in out
    assert "k=10: unbiased 0.8947 (binomials 0.8947), 1-(1-p)^k 0.8031" in out
    assert math.ceil(math.log(0.5) / math.log(0.99)) == 69 and 0.9**7 < 0.5 < 0.9**6
    assert f"{0.97**112:.3f}" == "0.033" and f"{0.243**6:.4f}" == "0.0002"
    assert f"{0.930**6:.3f}" == "0.647" and f"{0.942**6:.3f}" == "0.699"
    assert f"{(0.955 + 0.76 + 0.68 + 0.57 + 0.45) / 5:.3f}" == "0.683"
    assert f"{(1 + 0.82 + 0.73 + 0.645 + 0.505) / 5:.3f}" == "0.740"
    assert f"{0.648 * 0.47:.3f}" == "0.305" and f"{0.703 * 0.811:.3f}" == "0.570"
    assert f"{math.exp(-1.98):.2f}" == "0.14"
    has("$1.983 / (1.356 \\ln 2) = 2.110$", "$2.516 / (1.780 \\ln 2) = 2.039$",
        "$1 - 114\\,239/149\\,901 = 0.238$", "$64 \\times 1.356 = 86.8$", "$64 \\times 1.780 = 113.9$",
        "= 0.6009$", "$1 - (1 - 0.15)^5 = 0.5563$", "pass@10 is 0.8947, against 0.8031",
        "$0.9^7 = 0.478$", "from $L = 69$", "$0.97^{112} = 0.033$", "$0.243^6 = 0.0002$",
        "$0.930^6 = 0.647$ and $0.942^6 = 0.699$", "0.683 and 0.740",
        "$0.648 \\times 0.47 = 0.305$", "$0.703 \\times 0.811 = 0.570$", "$e^{-1.98} = 0.14$")


@pytest.mark.reference
def test_digits(capsys):
    out = printed(capsys, "digit_power")
    assert "padded 1: digit right 0.863, p^6 0.414, exact 0.450" in out
    assert "padded 2: digit right 0.883, p^6 0.475, exact 0.505" in out
    assert "pairs 1: digit right 0.517, p^6 0.019, exact 0.005" in out
    out = printed(capsys, "carries")
    for line in ("position 0 carry 0:  86 digits, right 0.953", "position 4 carry 1:  92 digits, "
                 "right 0.707", "position 4 carry 0: 108 digits, right 0.843",
                 "position 5 carry 0: 200 digits, right 0.995", "position 2 carry 1:  93 digits, "
                 "right 0.882"):
        assert line in out, line
    has("0.863 of the answer digits right, and $0.863^6 = 0.414$ against a measured exact match of 0.450",
        "0.883, $0.883^6 = 0.475$ against 0.505", "0.517 of the digits are right, $0.517^6 = 0.019$",
        "position 4, 0.843 and 0.707", "position 5, the units, 0.995")


@pytest.mark.reference
def test_longer(capsys):
    out = printed(capsys, "longer")
    assert "15,000 steps: validation 1.535" in out and "exact 1.000 0.935 0.075 0.000 0.000" in out
    has("the validation loss is 1.535 and exact match by digits is 1.000, 0.935, 0.075, 0 and 0",
        "527 laptop seconds")


@pytest.mark.reference
def test_samples(capsys):
    out = printed(capsys, "stops")
    assert "dedent: ended 0.836, parse 0.102" in out and "stops: ended 0.547, parse 0.086" in out
    out = printed(capsys, "best_of")
    assert "{'random': 0.125, 'mean log-prob': 0.188, 'sum log-prob': 0.344, 'any': 0.453}" in out
    out = printed(capsys, "pass_parse")
    assert "T=0.2: pass@1 0.070, pass@4 0.253, pass@16 0.734" in out
    assert "T=0.8: pass@1 0.086, pass@4 0.293, pass@16 0.719" in out
    has("0.547 end and 0.086 parse", "0.125 of the functions", "0.188, the highest sum for 0.344",
        "0.453 of the functions", "pass@1 0.070, pass@4 0.253, pass@16 0.734", "0.086, 0.293 and 0.719")


@pytest.mark.reference
def test_problem(capsys):
    out = printed(capsys, "problem")
    assert "pooled error 0.497; error on the first target token 0.417" in out
    for line in ("1-3: lines 69, exact 0.551, each line's own rate 0.643, all right but the first 0.884",
                 "4-6: lines 30, exact 0.233, each line's own rate 0.287, all right but the first 0.300",
                 "16-20: lines 64, exact 0.000, each line's own rate 0.068",
                 "21-31: lines 116, exact 0.095, each line's own rate 0.100"):
        assert line in out, line
    has("0.643, 0.287, 0.158, 0.059, 0.068 and 0.100", "0.551, 0.233, 0.140, 0.047, 0.000 and 0.095",
        "0.884 of the lines are right after the first token", "wrong 0.417 of the time",
        "0.300 against 0.233")
