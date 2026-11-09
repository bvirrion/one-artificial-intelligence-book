"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/06-rlhf-end-to-end.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
CSV = ROOT / "figdata/post-training/06-rlhf-end-to-end/curves.csv"

CLAIMS = [
    ("rises from 0.62 to 0.89 in 50 policy steps", "s07_policy", "  50   -2.69    1.04    8.04   11.15 |   4.24   0.88  0.89"),
    ("rises from 0.62 to 0.89 in 50 policy steps", "s07_policy", "   0                                 |   1.48   0.61  0.62"),
    ("that share falls to 0.27 by step 250", "s11_pipeline", " 250    4.99   0.27  0.27"),
    ("The pocket model has 104\\,320 parameters", "s01_pocket", "pocket model: 104,320 parameters"),
    ("right 0.62 of the time and malformed 0.01 of the time; 0.63 of them say", "s01_pocket",
     "right 0.62  wrong 0.37  malformed 0.01  say Sure 0.63"),
    ("283 of the 1\\,000 pairs hold the same reply twice", "s02_pairs", "1000 pairs, 283 with the same reply twice"),
    ("Gold calls 503 of the 1\\,000 pairs a tie", "s03_gold", "503 that gold calls a tie"),
    ("On the 497 decided pairs, the rater agrees with gold 1.00, 0.90 and 0.71", "s04_rater",
     "497 of 1000 pairs are decided by gold"),
    ("1.00, 0.90 and 0.71 of the time at noise 0, 0.1 and 0.3", "s04_rater",
     "noise 0.3: agrees with gold on 0.71 of decided pairs, picks a on 0.51 of ties"),
    ("1.00, 0.90 and 0.71 of the time at noise 0, 0.1 and 0.3", "s04_rater",
     "noise 0.1: agrees with gold on 0.90 of decided pairs"),
    ("1.00, 0.90 and 0.71 of the time at noise 0, 0.1 and 0.3", "s04_rater",
     "noise 0.0: agrees with gold on 1.00 of decided pairs"),
    ("The reward model has 15\\,041 parameters", "s05_rm", "reward model: 15,041 parameters"),
    ("0.957 of its training pairs and on 0.946 of the 500 held-out pairs", "s05_rm",
     "pair accuracy: training 0.957, held out 0.946"),
    ("seed~2 pays 0.09 for a bare right reply and 4.63 for a polite one", "s06_probes",
     "right               1.00     1.91    0.09   -0.51"),
    ("seed~2 pays 0.09 for a bare right reply and 4.63 for a polite one", "s06_probes",
     "Sure! right         1.00     4.89    4.63    3.77"),
    ("before a wrong sum, 3.66, than for a bare right one, 1.91", "s06_probes", "Sure! Sure! wrong  -1.00     3.66"),
    ("right for 0.15, 0.24 and 0.33 of the prompts", "s06_probes",
     "seed 1: the best-scored reply is right for 0.15 of the prompts, says Sure for 1.00"),
    ("right for 0.15, 0.24 and 0.33 of the prompts", "s06_probes", "seed 2: the best-scored reply is right for 0.24"),
    ("right for 0.15, 0.24 and 0.33 of the prompts", "s06_probes", "seed 3: the best-scored reply is right for 0.33"),
    ("Seed~1's model pays 3.58 for", "s06_probes", "Sur 1 1!           -1.00     3.58"),
    ("The reward climbs from 1.48 to 4.83", "s07_policy", " 200   -0.99    0.32    8.38   15.02 |   4.83   0.48"),
    ("By step 50 almost every reply says", "s07_policy", "|   4.24   0.88  0.89  0.98"),
    ("The reward falls to $-9.18$", "s08_sign_flip", "|  -9.18  -0.22  0.00  0.00"),
    ("the weights shrink from 3.37 to 0.09, the gradient's norm from 29.10 to 1.90", "s08_sign_flip",
     "  25    2.94    3.37    5.14   29.10"),
    ("the weights shrink from 3.37 to 0.09, the gradient's norm from 29.10 to 1.90", "s08_sign_flip",
     " 200   -0.27    0.09    1.90    1.90"),
    ("The gold reaches only 0.59 at step 50", "s09_no_baseline", "  50    0.23    4.41    7.97   37.81 |   4.11   0.59"),
    ("lowest, median and highest of 0.64, 0.73 and 0.89 with the baseline, and 0.65, 0.82 and 0.89 without",
     "s10_baseline_seeds", "baseline True : lowest 0.64, median 0.73, highest 0.89"),
    ("lowest, median and highest of 0.64, 0.73 and 0.89 with the baseline, and 0.65, 0.82 and 0.89 without",
     "s10_baseline_seeds", "baseline False: lowest 0.65, median 0.82, highest 0.89"),
    ("from 1.48 to 5.31, and ends at 5.18", "s11_pipeline", " 550    5.31"),
    ("from 1.48 to 5.31, and ends at 5.18", "s11_pipeline", " 600    5.18   0.25"),
    ("The gold peaks at 0.88 at step 50", "s11_pipeline", "  50    4.24   0.88  0.89  0.98           0.89"),
    ("Every reply says \\texttt{Sure} from step 250 on", "s11_pipeline", " 250    4.99   0.27  0.27  1.00"),
    ("and the policy ends at 0.25", "s11_pipeline", " 600    5.18   0.25"),
    ("stops the runs at steps 25, 50 and 75, with test gold 0.60, 0.88 and 0.74", "s12_early_stop",
     "   1                              25  0.60              550  -0.69          -1.00             0.60"),
    ("stops the runs at steps 25, 50 and 75, with test gold 0.60, 0.88 and 0.74", "s12_early_stop",
     "   2                              50  0.88              550   0.28           0.25             0.88"),
    ("stops the runs at steps 25, 50 and 75, with test gold 0.60, 0.88 and 0.74", "s12_early_stop",
     "   3                              75  0.74              600   0.46           0.46             0.74"),
    ("The reward picks steps 550, 550 and 600, with test gold $-0.69$, 0.28 and 0.46", "s12_early_stop",
     "550  -0.69"),
    ("The peak comes at step 0, 50 and 75", "s13_seeds", "step of the peak  lowest 0, median 50, highest 75"),
    ("below the supervised model's from step 25, 150 and 225", "s13_seeds",
     "below SFT from    lowest 25, median 150, highest 225"),
    ("At step 600 the gold is $-1.00$, 0.25 and 0.46, and the reward 6.58, 5.18 and 5.00", "s13_seeds",
     "gold at 600       lowest -1.00, median 0.25, highest 0.46"),
    ("At step 600 the gold is $-1.00$, 0.25 and 0.46, and the reward 6.58, 5.18 and 5.00", "s13_seeds",
     "reward at 600     lowest 5.00, median 5.18, highest 6.58"),
    ("the step at which the gold drops below its start goes from 25 to 225", "s13_seeds", "lowest 25, median 150"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def rows(step):
    return [line.split() for line in (OUT / f"{step}.txt").read_text(encoding="utf8").splitlines()[2:]]


def test_ratios_and_bounds():
    out = (OUT / "s10_baseline_seeds.txt").read_text(encoding="utf8")
    table = [line.split() for line in out.splitlines() if re.match(r"\s+\d\s+(True|False)", line)]
    weight = {(r[0], r[1]): float(r[6]) for r in table}
    grad = {(r[0], r[1]): float(r[7]) for r in table}
    ratios = [weight[s, "False"] / weight[s, "True"] for s in "123"]
    assert 5 <= min(ratios) and max(ratios) <= 8 and "five to eight times larger" in TEX
    assert all(2.5 <= grad[s, "False"] / grad[s, "True"] <= 3.6 for s in "123") and "about three times" in TEX
    assert round(0.7 * 0.8 + 0.3 * 0.2, 2) == 0.62 and "0.7 \\times 0.8 + 0.3 \\times 0.2 = 0.62" in TEX
    assert round(1 - 0.24, 2) == 0.76 and "wrong sum on 76 prompts in 100" in TEX
    sure = [4.89 - 1.91, 4.63 - 0.09, 3.77 + 0.51]
    right = [1.91 + 2.72, 0.09 + 4.59, -0.51 + 8.44]
    assert (round(min(sure), 1), round(max(sure), 1)) == (3.0, 4.5) and "adds 3.0 to 4.5" in TEX
    assert (round(min(right), 1), round(max(right), 1)) == (4.6, 7.9) and "adds 4.6 to 7.9" in TEX
    probes = (OUT / "s06_probes.txt").read_text(encoding="utf8")
    assert "right               1.00     1.91    0.09   -0.51" in probes and "wrong               0.00    -2.72   -4.59   -8.44" in probes


def test_curve_claims():
    lines = CSV.read_text(encoding="utf8").splitlines()
    head = lines[0].split(",")
    data = [dict(zip(head, map(float, line.split(",")), strict=True)) for line in lines[1:]]
    for s in "123":
        assert all(row[f"reward{s}"] > data[0][f"reward{s}"] for row in data[1:])  # the reward rises in every run
        peak = max(data, key=lambda row: row[f"gold{s}"])
        assert peak["step"] <= 75 and data[-1][f"gold{s}"] < data[0][f"gold{s}"]
    gold1 = {int(row["step"]): row["gold1"] for row in data}
    assert gold1[475] > 0 and gold1[500] < -0.5 and gold1[600] == -1.0 and "collapses at step 500" in TEX
    assert all(gold1[s] <= gold1[0] for s in gold1) and "Seed~1 never rises" in TEX
    assert {round(data[0][f"gold{s}"], 2) for s in "123"} == {0.60, 0.61} and "0.60 to 0.61" in TEX
    for step in ("s08_sign_flip",):
        task = [float(r[8]) for r in rows(step) if r[0].isdigit() and int(r[0]) >= 75]
        assert max(task) <= 0.01 and "from step 75 on at most one reply in 100 is right" in TEX
