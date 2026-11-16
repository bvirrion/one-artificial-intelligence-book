"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/05-deploying-models.tex").read_text(encoding="utf8")
               .split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    assert 1057 - 758 == 299 and round(0.299 * 885.5) == 265
    assert 23 + 4 == 27 and round(27 / 42, 2) == 0.64 and 15 * 25 == 375
    assert 23 * 115 == 2645 and 2645 + 100 == 2745 and 2745 - 375 == 2370
    assert 810 - 740 == 70 and round(1 / math.sqrt(2 * 19), 3) == 0.162
    assert round(19 / 33, 2) == 0.58 and round(100 * math.sqrt(0.58 * 0.42 / 33), 1) == 8.6 and 1 / 0.02 == 50
    assert round(9.90 / math.sqrt(4139), 3) == 0.154
    a, b = 9.90 ** 2 / 0.05, 13.13 ** 2 / 0.95
    assert round(a, 1) == 1960.2 and round(b, 1) == 181.5 and round(a / (a + b), 2) == 0.92
    n = 2.8 ** 2 * (a + b) / 0.25
    assert round(n) == 67163 and round(n / 885.5, 1) == 75.8 and round(1.96 + 0.84, 2) == 2.80
    assert round(9.90 / (9.90 + 13.13), 2) == 0.43 and round(9.90 + 13.13, 2) == 23.03
    assert round(0.5 * 885.5 * 76.6 * 0.25) == 8479 and 25 + 60 == 85
    for v in ("\\$265", "\\$2\\,370", "67\\,163", "75.8", "0.43", "\\$8\\,479", "= 8.6$ points"):
        assert v in SOL, v


@pytest.mark.reference
def test_scripts():
    rt = run("registry_twice.py")
    assert "trained : registered as v1, weights fbc5a98fb30a" in rt
    assert "random_state=1 : registered as v2" in rt and "same trees with random_state=1: True" in rt
    r2 = run("retrain_v2.py")
    assert "trained and served on v1: validation AUC 0.946, $758, test $810 per 1,000, threshold 0.14" in r2
    assert "trained and served on v2: validation AUC 0.958, $695, test $740 per 1,000, threshold 0.2" in r2
    sw = run("shadow_weeks.py")
    assert "all weeks: 977 disagreements, shadow right on 389 (40%)" in sw
    assert "lost on the disagreements: production $36,648, shadow $15,156" in sw
    ch = run("canary_hash.py")
    for frag in ("by order_id: canary - control over 20 salts: mean -215, spread (sd) 202",
                 "by card_id : canary - control over 20 salts: mean -294, spread (sd) 170",
                 "true difference on all test orders: -255"):
        assert frag in ch, frag
    sl = run("selective_labels.py")
    for frag in ("blocked 1,654, of which fraud 982", "explored 33: frauds let through 19, extra cost $1,636 ($19.4"):
        assert frag in sl, frag
    cl = run("canary_length.py")
    for frag in ("production $13.13, challenger $9.90; 885.5 orders a day",
                 "loss $ 500 per 1,000, canary 5%: run 75.9 days, decide after 135.9",
                 "loss $ 250 per 1,000, canary 5%: run 303.5 days, decide after 363.5",
                 "loss $ 250 per 1,000, canary 50%: run 76.6 days, decide after 136.6",
                 "loss $ 500 per 1,000, canary 20%: run 25.0 days, decide after 85.0"):
        assert frag in cl, frag
