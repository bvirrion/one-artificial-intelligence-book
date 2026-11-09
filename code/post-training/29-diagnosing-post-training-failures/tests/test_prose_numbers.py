"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/29-diagnosing-post-training-failures.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/29-diagnosing-post-training-failures"

CLAIMS = [
    ("the healthy run's 0.880, from 0.802 down to $-0.900$", "s05_template", "T1        0.82>0.34    0.228>0.112    0.922    2.86>4.02   0.62  -0.900"),
    ("One run takes 83 seconds from nothing to a served score: 0.880", "s01_bench",
     "healthy, seed 1: served score 0.880, trained from scratch in 83 s"),
    ("the held-out accuracy is 0.922, the reward rises from 2.86 to 4.02", "s02_dashboard",
     "reward-model held-out accuracy  0.922"),
    ("0.89 of the served replies are right", "s02_dashboard", "served: score 0.880, right 0.89, malformed 0.01"),
    ("The supervised loss stops near 0.34", "s02_dashboard", "supervised loss      0.820 -> 0.342"),
    ("D2 and D3 are all green and serve 0.470 and 0.802", "s03_data",
     "D2        0.75>0.08    0.194>0.038    0.950    5.53>9.09   1.80   0.470"),
    ("falls only from 0.56 to 0.51, the held-out accuracy falls to 0.826", "s03_data",
     "D1        0.82>0.34    0.559>0.510    0.826   -0.25>-0.26"),
    ("the policy's served score, 0.752", "s03_data", "0.17   0.752"),
    ("drive the supervised loss to 0.08", "s03_data", "D2        0.75>0.08"),
    ("a KL of 1.80 nats", "s03_data", "5.53>9.09   1.80"),
    ("0.078 below the healthy run", "s03_data", "0.46   0.802"),
    ("R1's reward rises fastest of all, to 7.53, and its score is 0.000", "s04_reward",
     "R1        0.82>0.34    0.228>0.112    0.922    2.68>7.53   2.40   0.000   0.00   0.00"),
    ("R3's reward model is perfect on held-out pairs, and the score is 0.432", "s04_reward",
     "R3        0.82>0.34    0.046>0.000    1.000    8.06>8.20   0.23   0.432"),
    ("R2 serves 0.880", "s04_reward", "R2        0.82>0.34    0.319>0.199    0.880    2.16>2.99   0.51   0.880"),
    ("Then T1 serves $-0.900$ and T2 serves 0.052", "s05_template", "-0.900   0.04   0.94"),
    ("0.09 of them right", "s05_template", "0.052   0.09   0.03"),
    ("0.94 of them are malformed", "s05_template", "-0.900   0.04   0.94"),
    ("O1's supervised loss barely moves, 0.80 to 0.76, and the run serves 0.072", "s06_optimiser",
     "O1        0.80>0.76"),
    ("N serves 0.880", "s06_optimiser", "N         0.84>0.34    0.260>0.090    0.936    4.74>5.91   0.53   0.880"),
    ("\\texttt{ValueError} on \\texttt{115+ur}", "s11_parser",
     "ValueError in the weekly report: invalid literal for int() with base 10: '115+ur'"),
    ("the server stops at id~20 where the tokeniser's stop is id~19", "s11_parser", "stop 20/19"),
    ("The slowest probe takes 10.1 seconds", "s07_probes", "shuffle              10.1 s"),
    ("the floor is 0.13", "s07_probes", "loss 3.05 -> 0.13"),
    ("ranks the right sum first on 84 to 92 probe prompts in 100", "s07_probes",
     "right > wrong 0.87, with Sure 0.84"),
    ("ranks the right sum first on 84 to 92 probe prompts in 100", "s07_probes",
     "right > wrong 0.91, with Sure 0.92"),
    ("One batch of 64 examples holds 48 distinct prompts, ten of them with two different replies", "s07_probes",
     "overfit batch: 48 distinct prompts, 10 with more than one reply"),
    ("under 0.713, the lowest healthy seed less two standard errors", "s07_probes", "low 0.713"),
    ("The order as written takes 15.2 seconds on average, the cheapest first 7.0, the best 6.7", "s09_order",
     "15.2 s on average (5.9 to 16.1), right kind 1.00"),
    ("The order as written takes 15.2 seconds on average, the cheapest first 7.0, the best 6.7", "s09_order",
     "6.7 s on average (0.0 to 16.1), right kind 1.00"),
    ("The right kind on 8 of 10 draws", "s10_blind", "right kind on 8 of 10"),
    ("There it served 0.665", "s10_blind", "draw 6: score  0.665, flags X.X.X.; 4 probes,  0.3 s; says unknown"),
    ("Draw~8 is O1", "s10_blind", "says unknown   was O1  WRONG"),
    ("The triage says ``unknown'' twice and ``template'' once, for R1 with T1", "s12_pairs",
     "R1+T1: score -0.930, flags ....TN, the union of the two rows; triage says template"),
    ("On the suite the run scores 0.068. Without the 174 two-digit sums it scores 0.146", "s13_suite_fix",
     "without the 174 two-digit sums: 0.146"),
    ("the slowest 9.9 seconds", "s14_checklist", "(9.9 s)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_figures():
    heat = list(csv.DictReader(open(FIG / "heat.csv", encoding="utf8")))
    assert len(heat) == 66 and sum(int(r["flag"]) for r in heat) == 19
    orders = {r["order"]: r for r in csv.DictReader(open(FIG / "orders.csv", encoding="utf8"))}
    assert float(orders["best"]["mean"]) == 6.71 and float(orders["as written"]["mean"]) == 15.16
    means = [float(r["mean"]) for r in csv.DictReader(open(FIG / "all_orders.csv", encoding="utf8"))]
    assert len(means) == 720 and round(min(means), 1) == 6.7 and round(max(means), 1) == 16.1
    assert "over all 720 orders the expected time runs from 6.7 to 16.1 seconds" in TEX
    assert "Cheapest first is within 0.4 seconds of the best" in TEX
    assert round(float(orders["cheapest first"]["mean"]) - float(orders["best"]["mean"]), 1) <= 0.4


@pytest.mark.reference
def test_the_stale_cache_time():
    from lab.sft import cached

    blind = cached("lab.fault_bench:blind_trial", seed=7)
    assert blind["draws"][7]["probes"]["seed_spread"]["seconds"] == 351.5
    assert "On draw~7 the seed probe took 351.5 seconds" in TEX
