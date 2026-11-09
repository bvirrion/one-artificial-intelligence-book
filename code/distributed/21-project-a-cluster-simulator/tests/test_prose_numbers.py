"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Numbers the prose derives from several outputs are recomputed from them."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


TEX = plain("parts/distributed/21-project-a-cluster-simulator.tex")
SOL = plain("parts/distributed/solutions/21-project-a-cluster-simulator.tex")
OUT = HERE / "outputs"


def out(step):
    return (OUT / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("the clock never moves", "s01_events", "the clock is stuck at 5 h after 100,000 events"),
    ("The failure at 2.0 hours goes before the end of the segment", "s01_events",
     " 2.0 h  machine 7 fails\n 2.0 h  segment ends"),
    ("640.8 failures a year against the 639.0 expected", "s02_machines", "640.8 failures a year, expected    639.0"),
    ("13.670 hours against $m/n = 13.710$", "s02_machines", "cluster MTBF 13.670 h, m / n = 13.710 h"),
    ("a failure comes every 0.423 hours", "s02_machines", "cluster MTBF  0.423 h"),
    ("the same 5.2 failures a year", "s03_rate_bug", "  124 machines:   5.2 failures a year"),
    ("the same 5.2 failures a year", "s03_rate_bug", " 4000 machines:   5.2 failures a year"),
    ("a failure every 1\\,684.6 hours", "s03_rate_bug", "cluster MTBF  1684.6 h"),
    ("an overhead of 1.007", "s04_job", "rollback True : overhead 1.007"),
    ("reports 0.332", "s04_job", "rollback False: overhead 0.332"),
    ("from $+0.56$ to $+2.89$", "s05_formula", "  +0.56"),
    ("from $+0.56$ to $+2.89$", "s05_formula", "  +2.89"),
    ("Young's 2.138 hours and the formula's best, 2.028", "s06_young",
     "  124  13.710      2.138         0.202              2.028     0.202"),
    ("best point, 1.817", "s06_young", "1.817     0.205"),
    ("Young costs 0.938 against the best 0.929", "s06_young", "0.753         0.938              0.646     0.929"),
    ("Young's 0.376 hours gives 4.216 against 4.038", "s06_young", "0.376         4.216              0.274     4.038"),
    ("59.4 and 58.8 failures per 100 hours", "s07_racks", "independent :  59.4 machine failures"),
    ("59.4 and 58.8 failures per 100 hours", "s07_racks", "racks of 16 :  58.8 machine failures"),
    ("every 3.19 hours instead of every 1.69", "s07_racks", "the job is stopped every  3.19 h"),
    ("every 3.19 hours instead of every 1.69", "s07_racks", "the job is stopped every  1.69 h"),
    ("moves $T$ from 0.753 to 1.033 hours and the overhead from 0.566 to 0.558", "s07_racks",
     "T = 0.753 h: overhead 0.566"),
    ("moves $T$ from 0.753 to 1.033 hours and the overhead from 0.566 to 0.558", "s07_racks",
     "T = 1.033 h: overhead 0.558"),
    ("the best of the sweep is 0.555", "s07_racks", "T = 1.000 h: overhead 0.555"),
    ("rises from 0.206 to 0.315", "s08_weibull", "  124  exponential     2.138        0.206"),
    ("rises from 0.206 to 0.315", "s08_weibull", "  124  Weibull 0.7     2.138        0.315"),
    ("moves from 1.817 to 1.496 hours", "s08_weibull", "1.817     0.205"),
    ("moves from 1.817 to 1.496 hours", "s08_weibull", "1.496     0.298"),
    ("on 1\\,000 machines from 0.640 to 0.527", "s08_weibull", "0.640     0.938"),
    ("on 1\\,000 machines from 0.640 to 0.527", "s08_weibull", "0.527     1.388"),
    ("from 35.0 to 68.0 stops a run and the overhead from 0.205 to 0.315", "s09_bad_machine",
     "all good       never      0.205          35.0"),
    ("from 35.0 to 68.0 stops a run and the overhead from 0.205 to 0.315", "s09_bad_machine",
     "one bad        never      0.315          68.0"),
    ("brings it back to 0.213", "s09_bad_machine", "one bad            2      0.213"),
    ("it retires 4.22 good machines a run", "s09_bad_machine", "all good           2      0.205          35.0             4.22"),
    ("retires 0.40 good machines a run", "s09_bad_machine", "all good           3      0.205          35.0             0.40"),
    ("still catches the bad one, at 0.216", "s09_bad_machine", "one bad            3      0.216"),
    ("The first spends 1.659 hours", "s10_two_levels", "remote every 2.000 h of work                  overhead 1.659"),
    ("the second 0.691", "s10_two_levels", "local every 0.250 h, every 6th save remote   overhead 0.691"),
    ("1.659 for a remote save every two hours, 0.938 at the best one-level interval, 0.691", "s10_two_levels",
     "remote every 0.646 h of work                  overhead 0.938"),
    ("the overhead is 23.410", "s11_spare", "     0     23.410"),
    ("Eight spares bring it to 7.537 and 24 to 0.943", "s11_spare", "     8      7.537"),
    ("Eight spares bring it to 7.537 and 24 to 0.943", "s11_spare", "    24      0.943"),
    ("The 24 spares cost 18\\,650 machine-hours a run", "s11_spare", "18,650"),
    ("0.697 against 0.947 under exponential failures", "s12_compare",
     "exponential      Young                  0.210 (0.005)    0.548 (0.009)    0.947 (0.013)"),
    ("0.697 against 0.947 under exponential failures", "s12_compare",
     "exponential      two levels             0.153 (0.005)    0.412 (0.007)    0.697 (0.009)"),
    ("1.284 against 1.713 under Weibull", "s12_compare", "0.983 (0.014)    1.713 (0.015)"),
    ("1.284 against 1.713 under Weibull", "s12_compare", "0.741 (0.013)    1.284 (0.014)"),
    ("at 124 machines, 0.225 against 0.322", "s12_compare", "one bad machine  Young, cordon at 2     0.225"),
    ("at 124 machines, 0.225 against 0.322", "s12_compare", "one bad machine  Young                  0.322"),
    ("1.853 against 1.961", "s12_compare", "0.958 (0.012)    1.853 (0.014)"),
    ("1.853 against 1.961", "s12_compare", "1.044 (0.014)    1.961 (0.015)"),
    ("two levels without one, 0.232", "s12_compare", "one bad machine  two levels             0.232"),
    ("two levels lose, 1.357 against 0.932", "s13_ablate",
     "two levels lose when every failure is hard                 with  1.357  without  0.932  holds"),
    ("holds at $z = +0.26$", "s14_acceptance", "PASS  the formula's limit, |z| < 3 (z = +0.26)"),
    ("432 standard errors from the formula", "s14_acceptance", "(z = -432)"),
    ("within five per cent", "s14_acceptance", "PASS  twice the machines, half the time between stops (5 %)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in out(step), f"{step} no longer prints: {printed}"


def table():
    rows = {}
    for line in out("s12_compare").splitlines()[2:]:
        model, policy = line[:16].strip(), line[17:36].strip()
        rows[model, policy] = [float(x) for x in re.findall(r"(\d+\.\d+) \(", line)]
    return rows


def test_the_comparison_ratios():
    rows = table()
    gains = [1 - two / one for model in ("exponential", "racks of 16", "Weibull 0.7", "one bad machine")
             for one, two in zip(rows[model, "Young"], rows[model, "two levels"], strict=True)]
    assert 0.2 <= min(gains) and max(gains) > 0.25 and max(gains) < 0.3  # "a fifth to over a quarter"
    rises = [w / e for policy in ("Young", "two levels")
             for w, e in zip(rows["Weibull 0.7", policy], rows["exponential", policy], strict=True)]
    assert 0.70 <= min(r - 1 for r in rises) and max(r - 1 for r in rises) <= 0.85
    assert "by a fifth to over a quarter" in TEX and "by 70 to 85~per cent" in TEX
    assert all(rows["exponential", "Young"][i] == rows["exponential", "Young, cordon at 2"][i] for i in range(4))


def test_the_derived_numbers():
    ten = re.search(r"overhead 1\.659", out("s10_two_levels")) and 1.659 / 0.691
    assert round(ten, 1) == 2.4 and "about two and a half times less" in TEX
    exact = (1.7 + 1 / 3) * math.expm1((1.0 + 1 / 6) / 1.7) / 1.0 - 1
    assert f"{exact:.3f}" == "1.005" and "the formula's 1.005" in TEX
    assert round(1.7 / (0.5 + 0.5 / 16), 1) == 3.2 and "$0.5 + 0.5/16$: 3.2 hours" in TEX
    assert round(1.496 / 2.138, 2) == 0.70 and round(0.527 / 0.753, 2) == 0.70 and "both about 0.7 of Young's" in TEX
    assert round(23.410 * 400 * 1000 / 1e6, 1) == 9.4 and "9.4 million machine-hours" in TEX
    assert round(1 - math.exp(-(1 / 3) / (1700 / 4000)), 2) == 0.54 and "about half the time" in TEX
    assert sum("holds" in line for line in out("s13_ablate").splitlines()) == 6
    assert "acceptance: PASS" in out("s14_acceptance")


def test_the_solutions_quote_the_spare_listing():
    assert "    24      0.943                   2.9" in out("s11_spare")
    assert "found 2.9 hours of waiting a run and an overhead of 0.943, close to the 0.938" in SOL
    assert "retires on a healthy cluster of 124" in SOL and "4.22" in out("s09_bad_machine")
