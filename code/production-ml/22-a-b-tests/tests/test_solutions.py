"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they rerun the 100,000-user shop."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/22-a-b-tests.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1
    assert round(math.sqrt(100_000 / 4), 1) == 158.1
    assert round(math.sqrt(10.83 * 25_000)) == 520 and 1_030 < 2 * 520.3 < 1_050
    assert (46_890 + 49_611) / 2 == 48_250.5 and 49_611 - 48_250.5 == 1_360.5
    assert round(2 * 1_360.5**2 / 48_250.5, 1) == 76.7
    assert (46_890 + 47_168) / 2 == 47_029 and round(2 * 139**2 / 47_029, 2) == 0.82
    # exercise 2
    assert round((5.05 / 2.47) ** 2, 2) == 4.18 and round(3_995_757 / 954_297, 2) == 4.19
    assert int(3_995_757 / 25) == 159_830 and round(159_830 / 50_000) == 3
    # exercise 3
    assert round(1 - 0.452**2, 3) == 0.796 and round(3_939_559 * 0.796 / 1e6, 2) == 3.14
    assert round(math.sqrt(0.5), 3) == 0.707
    # exercise 4
    assert 0.49 < 2_010_386 / 3_995_757 < 0.51
    # exercise 6
    assert round((0.224 - 0.090) * 100) == 13 and round(1 / (1 - 0.890)) == 9
    assert round(622_372 / 50_000) == 12
    # exercise 8
    assert round(0.1853 / 0.0203) == 9 and round(21_656 / 21_226 - 1, 4) == 0.0203
    # the problem
    assert [round(s * m, 2) for s, m in ((1.00, 1), (0.71, 1.5), (0.57, 2), (0.43, 3),
                                         (0.29, 4))] == [1.0, 1.06, 1.14, 1.29, 1.16]


SCRIPTS = {
    "capping.py": ["no cap cap inf: sd 58.889, 1 % needs 3,995,757 an arm, A/A p < 0.05 "
                   "in 0.044, true lift +0.0545",
                   "99th cap 232.16: sd 34.226, 1 % needs 2,010,386 an arm, A/A p < 0.05"
                   " in 0.046, true lift +0.0488",
                   "99.9th cap 749.26: sd 50.092, 1 % needs 3,088,261 an arm, A/A p < "
                   "0.05 in 0.058",
                   "99.99th cap 1737.01: sd 56.273, 1 % needs 3,688,401 an arm, A/A p < "
                   "0.05 in 0.050"],
    "cuped_metrics.py": ["sessions with pre_sessions: correlation 0.556, variance kept "
                         "0.691",
                         "orders with pre_sessions: correlation 0.229, variance kept "
                         "0.947",
                         "orders with pre_spend : correlation 0.248, variance kept 0.938",
                         "revenue with pre_spend : correlation 0.448, variance kept 0.799",
                         "people with no session before the test: 0.509",
                         "sessions share of its variance among them: 0.441",
                         "revenue share of its variance among them: 0.396"],
    "guardrail_rules.py": ["inert page true refunds +0.000: blocked by 'exclude a harm "
                           "above 10 %' 0.610, by 'no significant harm' 0.025",
                           "lighter page true refunds +0.051: blocked by 'exclude a harm"
                           " above 10 %' 0.855, by 'no significant harm' 0.070",
                           "regretted page true refunds +0.229: blocked by 'exclude a "
                           "harm above 10 %' 1.000, by 'no significant harm' 0.890",
                           "truth is +0.05: 622,372 users an arm"],
    "tau_sweep.py": ["true difference in conversion on day 14: 0.0064",
                     "tau 0.002: A/A stopped 0.000, power 0.215, median stop day 14",
                     "tau 0.005: A/A stopped 0.015, power 0.565, median stop day 13",
                     "tau 0.010: A/A stopped 0.015, power 0.555, median stop day 13",
                     "tau 0.020: A/A stopped 0.011, power 0.500, median stop day 14",
                     "tau 0.050: A/A stopped 0.005, power 0.410, median stop day 14"],
    "interference.py": ["orders filled: lift +0.1853 [+0.1388, +0.2317]",
                        "orders placed: lift +0.1859",
                        "orders filled 21,656.0 against 21,226.0, lift +0.0203",
                        "0.1982 against 0.2139 orders a user"],
    "price_of_looking.py": ["1 looks: naive 0.050, Bonferroni 0.050",
                            "2 looks: naive 0.080, Bonferroni 0.042",
                            "5 looks: naive 0.144, Bonferroni 0.033",
                            "14 looks: naive 0.220, Bonferroni 0.022",
                            "100 looks: naive 0.373, Bonferroni 0.008",
                            "1000 looks: naive 0.527, Bonferroni 0.001",
                            "the fixed test needs N = 785 pairs",
                            "14 looks, 1.0 N pairs: sequential power 0.481, median stop "
                            "at 1.00",
                            "14 looks, 1.5 N pairs: sequential power 0.717, median stop "
                            "at 0.71",
                            "14 looks, 2.0 N pairs: sequential power 0.862, median stop "
                            "at 0.57",
                            "14 looks, 3.0 N pairs: sequential power 0.973, median stop "
                            "at 0.43",
                            "14 looks, 4.0 N pairs: sequential power 0.995, median stop "
                            "at 0.29",
                            "14 looks: the sequential test reaches power 0.8 at 1.8 N",
                            "1000 looks, 1.0 N pairs: sequential power 0.537",
                            "1000 looks, 1.5 N pairs: sequential power 0.762",
                            "1000 looks, 2.0 N pairs: sequential power 0.889",
                            "1000 looks, 3.0 N pairs: sequential power 0.980",
                            "1000 looks, 4.0 N pairs: sequential power 0.997",
                            "1000 looks: the sequential test reaches power 0.8 at 1.7 N",
                            "Bonferroni power 0.550; fixed test 0.800"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("$\\sqrt{100\\,000/4} = 158.1$", "$\\delta > \\sqrt{10.83 \\times 25\\,000} "
              "= 520$", "$2 \\times 1\\,360.5^2 / 48\\,250.5 = 76.7$",
              "$2 \\times 139^2 / 47\\,029 = 0.82$", "$(5.05/2.47)^2 = 4.18$",
              "$3\\,995\\,757 / 954\\,297 = 4.19$", "$3\\,995\\,757 / 25 = 159\\,830$",
              "$1 - 0.452^2 = 0.796$", "$\\rho = \\sqrt{0.5} = 0.707$",
              "\\$232.16", "from 58.889 to 34.226", "needs 2\\,010\\,386 users",
              "\\$749.26, 3\\,088\\,261", "at the 99.99th, 3\\,688\\,401",
              "0.044 plain, then 0.046, 0.058 and 0.050", "+0.0545 in plain revenue",
              "+0.0488 capped", "sessions correlate 0.556", "keeps 0.691",
              "0.229 with pre-period sessions and 0.248 with pre-period spend, keeping "
              "0.947 and 0.938", "revenue correlates 0.448 with pre-period spend, keeping"
              " 0.799", "0.509 of people", "0.441 of the variance of sessions and 0.396",
              "blocked 0.610 of the time", "0.025 by", "rise 5.1\\,\\%",
              "blocked 0.855 and 0.070", "a harm of 22.9\\,\\%",
              "0.890 of the time by the second", "622\\,372 users an arm",
              "The true difference in conversion on day 14 is 0.0064",
              "0.000, 0.015, 0.015, 0.011 and 0.005", "0.215, 0.565, 0.555, 0.500 and"
              " 0.410", "14, 13, 13, 14 and 14", "+0.1853 in orders filled",
              "+0.1859 in orders placed", "21\\,656 orders against 21\\,226",
              "+0.0203", "0.1982 orders each in the test, against 0.2139",
              "0.050, 0.080, 0.144, 0.220, 0.373 and 0.527", "gave 0.207",
              "0.050, 0.042, 0.033, 0.022, 0.008 and 0.001", "$N = 785$ pairs",
              "0.481, 0.717, 0.862, 0.973 and 0.995", "at $1.8\\,N$",
              "0.537, 0.762, 0.889, 0.980 and 0.997", "at $1.7\\,N$",
              "1.00, 0.71, 0.57, 0.43 and 0.29", "$N$, $1.07\\,N$, $1.14\\,N$, "
              "$1.29\\,N$ and $1.16\\,N$", "power 0.550, the fixed test 0.800 and the ",
              "sequential test} 0.481"):
        assert s in SOL, s
