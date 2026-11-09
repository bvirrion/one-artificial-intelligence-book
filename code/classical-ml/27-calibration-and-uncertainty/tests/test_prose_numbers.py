"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/classical-ml/{HERE.name}.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("Its mean confidence on the test rows is 94 percent, and it is right 80 percent", "s01_overconfident",
     "test    : accuracy 0.803, mean confidence 0.944"),
    ("brings its calibration error from 0.143 to 0.032", "s04_temperature", "after : accuracy 0.803, mean confidence 0.784, ECE 0.032"),
    ("more confident still, 98.7 percent on average", "s11_noise", "network            0.944   0.987"),
    ("right 99.8 percent of the time with confidence 0.974", "s01_overconfident", "training: accuracy 0.998, mean confidence 0.974"),
    ("1\\,535 of 2\\,000 test rows sit in the top bin with mean confidence 0.996, and 87.4 percent of them are right",
     "s02_reliability", "0.95-1.00   1535     0.874       0.996"),
    ("rows it calls 0.88 sure are right 56 percent of the time, and rows it calls 0.53 sure, 54 percent", "s02_reliability",
     "0.85-0.90     78     0.564       0.877"),
    ("rows it calls 0.88 sure are right 56 percent of the time, and rows it calls 0.53 sure, 54 percent", "s02_reliability",
     "0.50-0.55     39     0.538       0.526"),
    ("The ECE is 0.143", "s02_reliability", "expected calibration error 0.143"),
    ("0.0819 with 50 bins on 100 rows, 0.0129 with 20 bins on our test set's 2\\,000", "s03_bins",
     "  100   0.0299   0.0551   0.0819"),
    ("0.0129 with 20 bins", "s03_bins", " 2000   0.0069   0.0129   0.0199"),
    ("scores 0.0059 with five bins", "s03_bins", " 2000   0.0059   0.0505   0.0522"),
    ("$T = 5.35$. Accuracy stays 0.803 and no prediction changes", "s04_temperature",
     "predictions changed by the temperature: 0"),
    ("the test NLL from 0.865 to 0.413", "s04_temperature", "ECE 0.143, NLL 0.865"),
    ("so the training rows ask for $T = 0.19$: sharper still. The test ECE rises from 0.143 to 0.185", "s05_on_training",
     "temperature fitted on training rows  : 0.19; test ECE 0.185"),
    ("Platt's $a = 0.185$ is the temperature's $1/T = 0.187$", "s06_platt_isotonic", "Platt a = 0.185, b = -0.052; 1/T = 0.187"),
    ("isotonic regression's log loss rises to 0.732 while the two one- or two-number methods stay at 0.413 and 0.414",
     "s06_platt_isotonic", "isotonic   : ECE 0.047, log loss 0.732"),
    ("The members score ECE 0.133 to 0.148. The ensemble's ECE is 0.099 and its NLL 0.618", "s07_ensemble",
     "ensemble: accuracy 0.817, ECE 0.099, NLL 0.618"),
    ("The members disagree on 21 percent of the test rows", "s07_ensemble", "members disagree: 0.210"),
    ("AUC 0.9097, nearly unchanged, but mean $p(\\text{good})$ 0.506 and error 0.119", "s08_boosted",
     "good rows weighted 4x : AUC 0.9097, mean p(good) 0.506 (share good 0.387), its calibration error 0.119"),
    ("Corrected: 0.358 and 0.037", "s08_boosted", "mean p(good) 0.358 (share good 0.387), its calibration error 0.037"),
    ("so it lands at 0.358 rather than 0.377", "s08_boosted", "mean p(good) 0.377"),
    ("cuts the reliability term from 0.0259 to 0.0031 and leaves the resolution almost as it was, 0.0984 to 0.1054",
     "s09_brier", "with temperature  0.1345    0.0031      0.1054"),
    ("Brier 0.2378", "s09_brier", "base rate always  0.2378    0.0006      0.0000"),
    ("Accuracy falls from 0.803 to 0.646. Every ECE rises: the temperature's from 0.032 to 0.259, the ensemble with its"
     " temperature from 0.038 to 0.200", "s10_shift", "  2.0       0.646         0.335        0.259        0.279        0.200"),
    ("above 0.95 on 94 percent of the noise. With its temperature: 0.930. The ensemble: 0.921", "s11_noise",
     "ensemble of five   0.915   0.921       0.649   0.716"),
    ("its members disagree on 26 percent of the noise rows", "s11_noise", "disagree: 0.261"),
    ("Keeping half the clean rows raises accuracy from 0.803 to 0.941. On blurred rows the same threshold keeps 64.5"
     " percent, not 50, and their accuracy is 0.795", "s12_reject", "0.807        0.482     0.941             0.645     0.795"),
    ("the same values to $2.2 \\times 10^{-16}$", "s13_sklearn", "mean p(good) 2.2e-16"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
