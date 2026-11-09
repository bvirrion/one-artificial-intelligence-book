"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/09-metrics-and-cross-validation.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("A model that knows nothing, at 99.49", "s01_always_no", "0.9949"),
    ("it finds 2 faults out of 90", "s02_confusion", "true positives 2"),
    ("Two of six alarms are real", "s03_precision", "0.333"),
    ("At 0.1, 146 machines are flagged and 14 are faulty", "s04_threshold", "0.100      146            14"),
    ("The AUC stays near 0.92", "s06_prevalence", "0.92"),
    ("falls from 0.92 to 0.14", "s06_prevalence", "0.141"),
    ("from 0.96 to 0.09", "s06_prevalence", "0.086"),
    ("a mean of 0.979", "s07_kfold", "0.979"),
    ("copying before the split gives an AUC of 0.79", "s10_oversample", "0.788"),
    ("the same copying gives 0.535", "s10_oversample", "0.535"),
    ("0.640 on coin flips", "s11_tune_report", "0.640"),
    ("climbs from 0.49 to 0.66", "s12_nested", "0.662"),
    ("0.28 where it was chosen, and 0.18 where it was not", "s13_threshold_chosen", "0.282"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
