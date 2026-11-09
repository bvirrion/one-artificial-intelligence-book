"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/classical-ml/10-data-leakage.tex").read_text(encoding="utf8").split())
# Term links unwrapped: the prose as the reader sees it.
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
OUT = HERE / "outputs"

CLAIMS = [
    ("A decent first number: 0.824", "s01_rentals", "0.824"),
    ("From 0.824 to 0.996", "s02_parts", "0.9956"),
    ("explains 0.941", "s03_scan", "registered   alone R^2   0.941"),
    ("manages 0.302", "s03_scan", "hour         alone R^2   0.302"),
    ("From 0.824 to 0.930", "s04_next_hour", "0.930"),
    ("fall from 0.824 to 0.649", "s05_in_time", "0.824          0.649"),
    ("stays at 0.929", "s05_in_time", "0.930          0.929"),
    ("from 0.649 to 0.686", "s05_in_time", "0.804          0.686"),
    ("2\\,040 rows to score", "s05_in_time", "in the fit 0  scored 2040"),
    ("0.852 with all batches", "s06_sensors", "0.852"),
    ("and 0.741 on batches", "s06_sensors", "0.741"),
    ("from 0.782 to 0.865", "s07_group", "0.865 0.782"),
    ("An AUC of 0.947", "s08_selected", "0.947"),
    ("0.526 with a spread of 0.074", "s09_pipeline", "0.526  spread 0.074"),
    ("one hundredth of a point", "s10_scaler", "gap in points -0.009"),
    ("0.943 with the planted field, 0.594 without", "s11_campaign", "0.594"),
    ("from 0.498 to 0.862", "s12_duplicates", "0.862"),
    ("adversarial AUC of 0.991", "s14_audit_run", "0.991"),
    ("The group gap is 0.018", "s14_audit_run", "0.018"),
    ("reports 0.946", "s14_audit_run", "sensors, random split    0.946"),
    ("the score of 0.823", "s14_audit_run", "sensors, batch split     0.823"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed
