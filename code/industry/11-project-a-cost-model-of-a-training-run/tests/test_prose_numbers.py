"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables or invented inputs with a fixed seed, so all are exact everywhere."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The rule gives $3.791\\times10^{25}$ FLOP for Llama~3.1 405B", "s02_flops", "6PD = 3.791e+25 FLOP"),
    ("341 TFLOP/s a GPU over Llama's stated hours", "s02_flops", "all hours     341 TFLOP/s"),
    ("343 over DeepSeek-V3's pre-training hours", "s02_flops", "pre-training  343 TFLOP/s"),
    ("the same delivered rate is 17.3\\,\\% of that peak", "s02_flops", "34.6% of 16-bit peak, 17.3% of 8-bit"),
    ("DeepSeek-V3's final run costs \\$5.576M", "s03_final", "DeepSeek-V3: $5.576M at $2.00"),
    ("At our base of \\$4.59 it costs \\$12.797M, and Llama~3.1 405B's \\$141.556M", "s03_final", "$12.797M at $4.59"),
    ("at \\$5.54, \\$15.446M and \\$170.854M", "s03_final", "$15.446M at $5.54"),
    ("\\$15.446M and \\$170.854M", "s03_final", "$170.854M at $5.54"),
    ("implies \\$5.51 a GPU-hour", "s03_final", "implies $5.51 a GPU-hour"),
    ("No budget of \\$100M builds 17.9 such models", "s04_headline", "a $100M budget builds 17.9"),
    ("DeepSeek-V3's programme costs \\$69.38M at its own \\$2, 12.4 times the final run, and staff is 60.7\\,\\%",
     "s05_programme", "programme    $   69.38M  = 12.4 x the final run"),
    ("DeepSeek-V3's programme costs \\$69.38M at its own \\$2, 12.4 times the final run, and staff is 60.7\\,\\%",
     "s05_programme", "$   42.09M   60.7%"),
    ("Llama~3.1 405B's costs \\$490.91M at \\$4.59, 3.5 times its final run", "s05_programme",
     "programme    $  490.91M  = 3.5 x the final run"),
    ("At \\$0.2778 a million tokens", "s06_serving", "$0.2778 a million tokens"),
    ("costs \\$81.22M in its first year", "s06_serving", "serving $  81.22M"),
    ("and passes it in month~11", "s07_lifetime", "passes training in month 11"),
    ("two years of serving are 0.25 times the programme", "s07_lifetime", "$   17.57M,  0.25 x training"),
    ("a swing of \\$98.2M on a base of \\$91.8M", "s08_tornado", "programme $91.8M at base"),
    ("a swing of \\$98.2M on a base of \\$91.8M", "s08_tornado", "staff           $   63.7M to $  161.9M, swing $  98.2M"),
    ("\\$424.7M on \\$490.9M", "s08_tornado", "experiments     $  349.4M to $  774.0M, swing $ 424.7M"),
    ("between \\$83.4M and \\$154.1M", "s09_mc", "P10 $83.4M, P50 $114.9M, P90 $154.1M"),
    ("with a median of \\$114.9M", "s09_mc", "P50 $114.9M"),
    ("between \\$366.5M and \\$667.9M", "s09_mc", "P10 $366.5M, P50 $503.4M, P90 $667.9M"),
    ("7.4 to 14.5 for the smaller run and 3.3 to 5.1 for the larger", "s09_mc", "P10 7.4, P50 10.2, P90 14.5"),
    ("7.4 to 14.5 for the smaller run and 3.3 to 5.1 for the larger", "s09_mc", "P10 3.3, P50 4.1, P90 5.1"),
    ("implies 5\\,937 TFLOP/s from each GPU", "s10_acceptance", "5,937 TFLOP/s a GPU, against a peak of 1,979"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    assert round(5.54 / 2.00, 2) == 2.77 and "our range spans 2.77 times" in TEX
    assert round(5937 / 1979) == 3 and "three times the hardware's 8-bit peak" in TEX
    assert 81.22 > 69.38 and "more than its whole programme" in TEX
    assert 114.9 > 91.8 and "The median is above the base" in TEX
    assert round(989.5 * 2) == 1979
