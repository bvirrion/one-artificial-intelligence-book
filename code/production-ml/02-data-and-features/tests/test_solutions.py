"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/02-data-and-features.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert round(2.289309 - 1, 4) == 1.2893 and round(1.050713 - 1, 4) == 0.0507
    assert round(2.289309 / 1.050713, 2) == 2.18 and round(1.289309 / 0.050713, 1) == 25.4
    assert (5 + 300) / 2 == 152.5 and round(152.5 / 600, 2) == 0.25
    assert round(0.8 / (1 - math.exp(-0.8)), 2) == 1.45
    assert 1066 - 578 == 488 and round(488 / 1914, 3) == 0.255 and 1066 - 1058 == 8
    assert 1058 - 578 == 480 and 849 - 810 == 39
    per_year = 84124 / 95 * 365
    assert round(84124 / 95, 1) == 885.5 and round(per_year) == 323213
    assert round(480 * per_year / 1000, -3) == 155000 and round(39 * per_year / 1000, -2) == 12600
    assert round(0.480 / (104.0 * 0.0184), 3) == 0.251
    good_off, good_srv = 0.0187 - 0.728 * 0.0184, 0.0094 - 0.428 * 0.0184
    assert round(good_off, 5) == 0.00530 and round(good_srv, 5) == 0.00152
    assert round(25 * (good_off - good_srv) * 1000) == 95 and round(104.0 * 0.0184 * 0.300 * 1000) == 574
    assert round(104.0 * 0.0184 * 0.300 * 1000 - 25 * (good_off - good_srv) * 1000) == 480
    for v in ("25.4", "\\$155\\,000", "\\$12\\,600", "\\$480", "30.0 points"):
        assert v in SOL, v


def test_scripts_without_training():
    age = run("asof_age.py")
    assert "orders where the two differ: 81.12%" in age and "median 384" in age and "24 h 99.77%" in age
    assert "orders with no earlier order on the card: 13.25%" in age
    assert "agree with the store on 100.00%" in run("asof_fix.py")
    for v in ("384 hours", "99.77", "13.25", "100.00"):
        assert v in SOL, v


@pytest.mark.reference
def test_scripts_that_train():
    ws = run("window_sweep.py")
    for line in ("card_orders_10min AUC 0.887", "card_orders_1h AUC 0.920", "card_orders_6h AUC 0.933 AP 0.725",
                 "card_orders_24h AUC 0.925", "card_orders_7d AUC 0.898"):
        assert line in ws, line
    rs = run("refresh_sweep.py")
    assert "refresh 60 s: served AUC 0.967" in rs and "refresh 300 s: served AUC 0.946" in rs
    st = run("train_stale.py")
    assert "trained on point-in-time values : served AUC 0.936" in st and "trained on served values : served AUC 0.938" in st
    lc = run("leak_cost.py")
    assert "promised $810 delivered $849" in lc and "promised $578 delivered $1,058" in lc
    assert "blocks 1.87% offline, 0.94% served, recall 72.8% offline, 42.8% served" in lc
    assert "recall 63.5% offline, 54.9% served" in lc and "promised $1,066 delivered $1,066" in lc
