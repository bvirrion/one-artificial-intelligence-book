"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/11-ml-platforms.tex").read_text(encoding="utf8").split())
sys.path.insert(0, str(HERE / "exercises"))
import platform_costs as P  # noqa: E402


def run(script: str) -> str:
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True, check=True)
    return " ".join(out.stdout.split())


def test_arithmetic():
    retrain = sum(m[2] * m[3] for m in P.FLEET)
    upkeep, incidents = 6 * len(P.FLEET), sum(m[4] for m in P.FLEET) * 16 / 12
    total = retrain + upkeep + incidents
    assert retrain == 118 and upkeep == 66 and round(incidents, 1) == 33.3 and round(total, 1) == 217.3
    assert [round(100 * x / total) for x in (retrain, upkeep, incidents)] == [54, 30, 15]
    s = 25 - 5 - 20 / 36
    assert round(s, 2) == 19.44 and round(420 / s, 1) == 21.6 and round(280 / s, 1) == 14.4
    assert 877 - 803 == 74 and 935 - 756 == 179
    on = P.BEFORE - P.AFTER - P.ONBOARD / P.MONTHS
    assert round(on, 2) == 15.20 and round(0.6 * on + 2, 2) == 11.12
    assert round(70 / (30 * (0.6 * on + 2)), 2) == 0.21 and round(70 / (60 * (0.6 * on + 2)), 3) == 0.105
    assert round(P.BUILD / P.MONTHS + P.TEAM, 1) == 326.7 and round(on / (on + 2), 2) == 0.88
    assert 48 - 11 == 37 and 48 - 33 == 15 and round(3 * on, 1) == 45.6
    assert round(223 - 114) == 109 and 216 == 52 * 3 + 60
    for phrase in ("54\\,\\%", "\\$74 less", "\\$179 more", "$420/19.44 = 21.6$", "$280/19.44 = 14.4$",
                   "70 / (30 \\times 11.12) = 0.21", "for 60 models, 0.105", "15.20/17.20 = 0.88",
                   "37 of the 48 months", "from a loss of 14 hours"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "what_reruns.py": ["train on 250 days ran: split, train, threshold, evaluate, register",
                           "features refactored, same output ran: features",
                           "a new label (kind 4 only) ran: labels, train, threshold, evaluate, register"],
        "cache_keys.py": ["catalogue naive nothing yes", "catalogue declared features, train, evaluate no",
                          "library naive nothing yes", "library declared train, evaluate no",
                          "today naive nothing yes", "today declared split, train, evaluate no"],
        "duplicate_feature.py": ["rolling 24 h rolling 24 h 0.12 2.31% 877", "rolling 24 h calendar day 0.12 1.93% 803",
                                 "calendar day rolling 24 h 0.22 2.46% 935", "calendar day calendar day 0.22 1.65% 756"],
        "fleet_pages.py": ["11 183 3.5 3.36 1.27", "20 333 6.3 3.52 1.33", "40 665 12.6 3.70 1.40",
                           "80 1331 25.2 3.87 1.46"],
        "rerun_savings.py": ["216 runs; without a cache 223 worker-hours, with 114", "retraining (156 runs): 161 -> 99"],
        "paved_path.py": ["20% 27.8 28.4 567 570", "30% 32.5 29.7 618 588", "f > 0.210"],
        "build_or_wait.py": ["0 0% 15.4 21.8 20.5", "4 0% 26.0 27.0 26.4 21.5 models, month 33",
                             "8 0% 36.9 32.5 32.6 21.5 models, month 17", "12 0% 48.4 38.2 39.1 21.5 models, month 11",
                             "4 50% 26.0 23.1 23.3 16.4 models, month 18", "from a loss of 14 hours",
                             "growth 4: now 26.4, in a year 25.6, saving 0.57", "growth 0: now 21.3, in a year 20.0, saving 0.52",
                             "growth 12: now 37.5, in a year 37.8, saving 0.71"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
