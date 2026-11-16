"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference` and need the local MovieLens copy: they
skip when it is absent."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/21-project-a-recommender.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())
DATA = ROOT / ".data-cache/movielens/ml-latest-small/ratings.csv"


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    assert 1.3 < 0.0492 / 0.0367 < 1.37 and 0.6 < 0.0223 / 0.0348 < 0.67
    # exercise 2
    assert round((10.3721 - 8.9524) / 2, 2) == 0.71 and 5 < 0.71 / 0.136 < 5.5
    assert round(24.65 - 16.52, 2) == 8.13 and round(25.57 - 14.76, 2) == 10.81
    assert 3.5 < (10.81 - 8.13) / 0.71 < 4
    # exercise 3
    assert round(0.1160 / 0.0144) == 8 and round(0.2 / 0.0144) == 14
    assert 1_900 < 4 * 508 < 2_100
    # exercise 4
    assert round(100 * (0.0715 - 0.0570), 2) == 1.45
    assert round(100 * (0.0715 - 0.0564), 2) == 1.51
    assert round(100 * (0.0715 - 0.0636), 1) == 0.8
    assert round(100 * (0.0715 - 0.0669), 2) == 0.46
    assert round(100 * (0.0715 - 0.0675), 2) == 0.40
    assert 1.5 < 100 * (0.0239 - 0.0056) < 2
    # exercise 5
    assert round(100 * (0.0993 / 0.0692 - 1)) == 43
    assert round(100 * (0.1030 / 0.0761 - 1)) == 35
    # exercise 6
    assert round(0.0764 / 0.0367, 1) == 2.1 and round(0.1918 / 0.0570, 2) == 3.36
    assert round(0.1918 / 0.0764, 1) == 2.5 and round(100 * (0.0570 / 0.0367 - 1)) == 55
    # exercise 7
    assert round(100 * (1 - 6.88 / 11.48)) == 40
    # the problem
    assert round(0.587 * 0.1178, 4) == 0.0691 and round(0.376 * 0.0061, 4) == 0.0023
    assert round(0.0691 + 0.0023, 4) == 0.0714 and round(100 * 0.0691 / 0.0714) == 97
    assert [round(x / 0.95, 2) for x in (0.49, 0.62, 0.73)] == [0.52, 0.65, 0.77]
    assert 147 * 100 == 14_700 and round(14_700 / 610) == 24


SCRIPTS = {
    "popularity_recent.py": ["recall at 10 0.0492 (all time 0.0367)",
                             "gain +0.0223 [+0.0111, +0.0334] PASS"],
    "sim_seeds.py": ["gain +9.659", "gain +9.541", "gain +9.777", "gain +9.893",
                     "gain +9.793", "sd 0.136"],
    "users_needed.py": ["gain 0.0144, sd of the per-user difference 0.1160: 508 users",
                        "100 users: the test passes in 21", "200 users: the test passes"
                        " in 42", "400 users: the test passes in 66",
                        "610 users: the test passes in 91"],
    "feature_drop.py": ["without tower score test recall at 10 0.0570",
                        "without ALS score test recall at 10 0.0564",
                        "without popularity test recall at 10 0.0636",
                        "without last year test recall at 10 0.0636",
                        "without genre match test recall at 10 0.0669",
                        "without history length test recall at 10 0.0675"],
    "leak_size.py": ["train only two towers recall at 10 on the validation 0.0692",
                     "train only ALS recall at 10 on the validation 0.0761",
                     "validation two towers recall at 10 on the validation 0.0993",
                     "validation ALS recall at 10 on the validation 0.1030"],
    "random_split.py": ["by time split: popularity recall at 10 0.0367",
                        "by time split: ALS recall at 10 0.0570",
                        "random split: popularity recall at 10 0.0764",
                        "random split: ALS recall at 10 0.1918"],
    "rating_simulator.py": ["popularity clicks in 14 days 11.48",
                            "ALS clicks in 14 days 8.18, lift -0.29",
                            "two towers clicks in 14 days 6.34, lift -0.45",
                            "system clicks in 14 days 6.88, lift -0.40"],
    "short_history.py": ["last 1 ratings: system recall at 10 0.0407",
                         "last 3 ratings: system recall at 10 0.0597",
                         "last 5 ratings: system recall at 10 0.0734",
                         "last 20 ratings: system recall at 10 0.0800",
                         "first 1 ratings: system recall at 10 0.0144",
                         "first 3 ratings: system recall at 10 0.0243",
                         "first 5 ratings: system recall at 10 0.0246",
                         "first 20 ratings: system recall at 10 0.0456"],
    "offline_online.py": ["offline lift 0.946 [0.551, 1.467]",
                          "simulated lift 0.620 [0.558, 0.686]",
                          "ratio 0.656 [0.430, 1.091]",
                          "offline gain 0.0348, sd per user 0.1502, users for power 0.8: 147",
                          "simulated gain 9.6590, sd per user 9.0326, users for power 0.8: 7"],
}


@pytest.mark.reference
@pytest.mark.skipif(not DATA.exists(), reason="the local MovieLens copy is absent")
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("recall at 10 of 0.0492, against 0.0367", "by 0.0223 with an interval from "
              "0.0111 to 0.0334", "the 0.0348 it had",
              "9.659, 9.541, 9.777, 9.893 and 9.793", "standard deviation of 0.136",
              "from 8.952 to 10.372, a half-width of 0.71", "from 8.13 to 10.81 clicks",
              "The gain over ALS is 0.0144", "standard deviation of 0.1160",
              "needs 508 users", "21 times in 100 with 100 users, 42 with 200, 66 with 400"
              " and 91 with 610", "one user in 14",
              "Without the tower score it falls to 0.0570, without the ALS score to 0.0564,"
              " without either popularity feature to 0.0636, without the genre match to "
              "0.0669 and without the history length to 0.0675",
              "from 0.0056 to 0.0239", "find 0.0692 (towers) and 0.0761 (ALS)",
              "find 0.0993 and 0.1030", "by 43 and 35\\,\\%",
              "popularity's recall at 10 is 0.0764 and ALS's 0.1918",
              "against 0.0367 and 0.0570", "it is 55\\,\\% better",
              "11.48 clicks a user in 14 days, ALS 8.18, the towers 6.34 and the system "
              "6.88", "the system by 40\\,\\%", "0.0407 against 0.0367",
              "with the last 3 it reaches 0.0597, with the last 5 0.0734",
              "with the last 20, 0.0800", "(0.0144, 0.0243, 0.0246)", "(0.0456)",
              "0.946 with an interval from 0.551 to 1.467",
              "0.620, from 0.558 to 0.686", "0.656, with an interval from 0.430 to 1.091",
              "$0.587 \\times 0.1178 = 0.0691$", "$0.376 \\times 0.0061 = 0.0023$",
              "together $0.0714$", "97\\,\\% of its offline hits",
              "$0.49/0.95 = 0.52$, $0.62/0.95 = 0.65$ and $0.73/0.95 = 0.77$",
              "standard deviation of 0.1502", "needs 147 users", "9.659 clicks with a "
              "standard deviation of 9.033, and it needs 7",
              "$147 \\times 100 = 14\\,700$", "about 24 times the 610"):
        assert s in SOL, s
