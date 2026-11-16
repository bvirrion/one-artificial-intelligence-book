"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/03-training-serving-skew.tex").read_text(encoding="utf8")
               .split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(84124 * 0.0559) == 4703 and round(84124 * 0.055917) == 4704
    assert 1517 - 616 == 901 and round(0.901 * 885.5) == 798 and 635 - 616 == 19 and 635 - 626 == 9
    assert round(19 * 0.8855) == 17
    assert round(300 * 885.5 * 365 / 1e6) == 97 and round(300 * 2000 * 86400 * 365 / 1e13, 1) == 1.9
    assert round(0.1325 * 1000) == 132
    assert round(math.log(1 - 0.055917), 6) == -0.057541 and round(math.log(0.01), 4) == -4.6052
    assert round(math.log(0.01) / math.log(1 - 0.055917), 2) == 80.03 and round(4.6052 / 0.055917, 1) == 82.4
    assert round(-math.log(0.05), 1) == 3.0
    assert round(235 / 8.855, 1) == 26.5
    assert math.ceil(4.6052 / 0.0010005) == 4603 and round(4603 / 7, 1) == 657.6 and round(657.6 / 885.5, 2) == 0.74
    assert f"{657.6 / 172_800_000:.1e}" == "3.8e-06" and 2000 * 86400 == 172_800_000
    assert round(0.04321 * 84124) == 3635 and 2634 + 401 == 3035 and round(2634 / 84124, 4) == 0.0313
    assert math.ceil(math.log(0.01) / math.log(1 - 2634 / 84124)) == 145
    assert round(4603 / 0.01 / 25 / 3600, 1) == 5.1 and round(4603 / 0.01 / 885.5 / 365, 1) == 1.4
    for v in ("\\$798", "4\\,704", "4\\,603", "657.6", "3\\,635", "145", "26.5"):
        assert v in SOL, v


@pytest.mark.reference
def test_scripts():
    fz = run("fuzz_parity.py")
    assert "TZ=Etc/GMT+5: first failing batch per feature {'hours_since_card_prev': 1}" in fz
    assert "TZ=UTC: first failing batch per feature {'hour_local': 1, 'hours_since_card_prev': 1}" in fz
    dc = run("default_choice.py")
    for line in ("NaN (missing) : AUC 0.944, blocks 1.45%, $626", "0 hours : AUC 0.944, blocks 1.61%, $614",
                 "-1 (a sentinel) : AUC 0.943, blocks 1.74%, $620", "1 year : AUC 0.943, blocks 1.70%, $631"):
        assert line in dc, line
    oc = run("other_clocks.py")
    for line in ("Etc/GMT+5 : hour shifted by 0, AUC 0.944, blocks 1.45%, $626",
                 "UTC : hour shifted by 5, AUC 0.938, blocks 1.82%, $667",
                 "Europe/Paris: hour shifted by 6, AUC 0.938, blocks 1.89%, $681",
                 "Asia/Tokyo : hour shifted by 14, AUC 0.941, blocks 1.78%, $674"):
        assert line in oc, line
    cr = run("cents_report.py")
    assert "amount in cents : mismatch 100.00%, decisions changed 988, blocks 2.62%, $787" in cr
    assert "amount + 1 cent : mismatch 100.00%, decisions changed 0" in cr and "decisions changed 37" in cr
    sg = run("silent_gap.py")
    for frag in ("q 5.5917% n(99%) 81", "q 4.3210% n(99%) 105", "q 1.9471% n(99%) 235", "q 0.0114% n(99%) 40,339",
                 "4555.4", "26.5"):
        assert frag in sg, frag
