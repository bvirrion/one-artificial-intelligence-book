"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/19-compute-optimal-training.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
SOL = " ".join((ROOT / "parts/pretraining/solutions/19-compute-optimal-training.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("from 34\\,056 to 934\\,656 parameters", "s01_budget", "d24h2N1        34,056"),
    ("from 34\\,056 to 934\\,656 parameters", "s01_budget", "G5            934,656"),
    ("what G3, the book's model, spends on 1\\,048\\,576 tokens: $9.52 \\times 10^{11}$", "s01_budget",
     "the budget: 9.523e+11 FLOPs"),
    ("buys the smallest model 6\\,809\\,600 tokens and the largest 171\\,008", "s01_budget",
     "d24h2N1        34,056      139,848  6,809,600"),
    ("buys the smallest model 6\\,809\\,600 tokens and the largest 171\\,008", "s01_budget",
     "G5            934,656    5,583,360    171,008      167"),
    ("The lowest loss, 3.2364, belongs to the 40-dimensional model of 84\\,000 parameters on 2\\,222\\,080 tokens, "
     "26.5 tokens a parameter", "s02_sweep", "d40h2N2        84,000   2,222,080          26.5    3.2364"),
    ("G1 sees 4.66 million tokens", "s02_sweep", "G1             48,480   4,659,200          96.1    3.3655"),
    ("364 and 167 updates, of which 100 are warmup", "s01_budget", "G4            442,080    2,553,696    372,736      364"),
    ("At $3.81 \\times 10^{12}$ operations the lowest loss is G3's, 2.9109, at 24.5 tokens a parameter", "s03_second",
     "G3            171,264   4,194,304          24.5    2.9109"),
    ("The first optimum is near 78\\,033 parameters on 2\\,453\\,755 tokens, 31.4 tokens a parameter; the second near "
     "165\\,703 on 4\\,341\\,413, 26.2", "s04_ratio", "optimum near P 78,033 on D 2,453,755, 31.4 tokens a parameter"),
    ("the second near 165\\,703 on 4\\,341\\,413, 26.2", "s04_ratio",
     "optimum near P 165,703 on D 4,341,413, 26.2 tokens a parameter"),
    ("The optimum moves from 78\\,033 to 86\\,830 parameters across the seeds, 31.4 to 24.7", "s07_seeds",
     "optimum near P 86,830, 24.7 tokens a parameter"),
    ("from the mean of the seeds it is 81\\,643, 28.3 tokens a parameter", "s07_seeds",
     "mean of the seeds: optimum near P 81,643, 28.3 tokens a parameter"),
    ("G2's first seed is 0.05 above its other two", "s07_seeds", "3.3655, 3.2364, 3.3021"),
    ("G2's first seed is 0.05 above its other two", "s07_seeds", "3.3611, 3.2099, 3.2578"),
    ("G2's first seed is 0.05 above its other two", "s07_seeds", "3.3577, 3.2208, 3.2430"),
    ("Read off the longer runs, G3's loss is 0.121 too high and G5's 0.037", "s05_one_schedule",
     "G3         1,048,576   3.4149   3.5359 +0.1210"),
    ("Read off the longer runs, G3's loss is 0.121 too high and G5's 0.037", "s05_one_schedule",
     "G5           171,008   4.0125   4.0496 +0.0372"),
    ("near 84\\,588 parameters with their own schedules and near 83\\,830", "s05_one_schedule",
     "own schedules: optimum near P 84,588 on D 2,315,703, loss 3.284"),
    ("near 84\\,588 parameters with their own schedules and near 83\\,830", "s05_one_schedule",
     "read off the 4x runs: optimum near P 83,830 on D 2,342,032, loss 3.370"),
    ("The smallest model runs at 15.01 GFLOP/s and G5 at 54.25", "s08_clock", "d24h2N1    6,809,600     63.5    15.01"),
    ("The smallest model runs at 15.01 GFLOP/s and G5 at 54.25", "s08_clock", "G5           171,008     17.6    54.25"),
    ("G3's short run takes 6.7 s alone and 14.9 s sharing its core", "s08_clock",
     "6.7 s alone, 14.9 s sharing its core"),
    ("buys G3 1\\,168\\,436 tokens when the core is its own and 528\\,720", "s08_clock",
     "buys 1,168,436 tokens alone and 528,720 loaded"),
    ("G1 at the second budget makes 5.02 passes over the training split, and its held-out loss is still 0.0016 below",
     "s09_unique", "G1         18,636,800    5.02    3.2352    3.2336 -0.0016"),
    ("No run's held-out loss is more than 0.006 above", "s09_unique", "G2          6,658,048    1.79    2.9472    2.9527  0.0055"),
    ("Kaplan's form predicts 78\\,628 and 164\\,668 parameters", "s06_law",
     "kaplan   P    78,628 on D   2,018,529,  25.7 tokens a parameter, loss 3.353; P +1%"),
    ("Kaplan's form predicts 78\\,628 and 164\\,668 parameters", "s06_law",
     "kaplan   P   164,668 on D   3,855,334,  23.4 tokens a parameter, loss 2.984; P -1%"),
    ("The floor form predicts 67\\,890 and 91\\,609, 13\\,\\% and 45\\,\\% too small", "s06_law",
     "hoffmann P    67,890 on D   2,337,804,  34.4 tokens a parameter, loss 3.351; P -13%"),
    ("The floor form predicts 67\\,890 and 91\\,609, 13\\,\\% and 45\\,\\% too small", "s06_law",
     "hoffmann P    91,609 on D   6,929,981,  75.6 tokens a parameter, loss 2.936; P -45%"),
    ("The straight line has no optimum", "s06_law", "line     the line form has no optimum at a fixed budget"),
    ("At Gopher's budget, the body's parameters give 92.6 tokens a parameter, the source's 59.1 and the refit 18.4",
     "s10_replication", "C 5.76e+23: P 3.219e+10, D 2.982e+12,   92.6 tokens a parameter"),
    ("the source's 59.1 and the refit 18.4", "s10_replication", "C 5.76e+23: P 4.031e+10, D 2.382e+12,   59.1"),
    ("the source's 59.1 and the refit 18.4", "s10_replication", "C 5.76e+23: P 7.225e+10, D 1.329e+12,   18.4"),
    ("from 50 to 139 between", "s10_replication", "C 1.00e+21: P 1.824e+09, D 9.136e+10,   50.1"),
    ("from 50 to 139 between", "s10_replication", "C 3.80e+25: P 2.135e+11, D 2.967e+13,  139.0"),
    ("from 21.6 to 16.5 under Besiroglu", "s10_replication", "C 1.00e+21: P 2.778e+09, D 5.999e+10,   21.6"),
    ("from 21.6 to 16.5 under Besiroglu", "s10_replication", "C 3.80e+25: P 6.187e+11, D 1.024e+13,   16.5"),
    ("Llama~3's own fit gave 41.2 at its budget", "s10_replication", "41.2 tokens a parameter; trained"),
    ("Chinchilla's loss equals the optimum's to three decimals", "s10_replication",
     "18.4 tokens a parameter, loss 1.974"),
    ("Chinchilla's loss equals the optimum's to three decimals", "s10_replication",
     "Chinchilla, 7e10 on 1.4e12: loss 1.974; Gopher, 2.8e11 on 3e11: 2.000"),
    ("Half the size needs 93 tokens a parameter and 1.259 times the training", "s11_serving",
     "   0.5       93      1.259          1.385          2.514         13.802"),
    ("Serving $10^{13}$ tokens, it costs 2.514 against the compute-optimal model's 3.509; serving $10^{14}$, the size "
     "of 0.3 costs 10.139 against 26.086", "s11_serving", "   1.0       18      1.000          1.251          3.509         26.086"),
    ("the size of 0.3 costs 10.139", "s11_serving", "   0.3      534      2.613          2.688          3.366         10.139"),
    ("0.7 or 1.5 times the size costs 5\\,\\% more", "s11_serving", "   0.7       40      1.054"),
    ("0.7 or 1.5 times the size costs 5\\,\\% more", "s11_serving", "   1.5        9      1.053"),
    ("$P_{\\mathrm{opt}} = 78\\,628$", "s06_law", "kaplan   P    78,628"),
    ("\\ln(4\\,341\\,413/2\\,453\\,755)", "s04_ratio", "on D 4,341,413"),
    ("$2\\,018\\,529 \\times 78\\,628/78\\,033", "s06_law", "on D   2,018,529"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX or phrase in SOL, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    import math
    assert round(139_848 / 34_056, 1) == 4.1 and round(5_583_360 / 934_656) == 6
    assert round(3.3655 - 3.2364, 2) == 0.13 and round(3.3021 - 3.2364, 2) == 0.07 and round(4.0125 - 3.2364, 2) == 0.78
    assert round(2.9527 - 2.9109, 2) == 0.04 and round(3.1522 - 2.9109, 2) == 0.24
    assert round(63.5 + 43.2 + 36.7 + 35.8 + 31.9 + 23.9 + 17.6) == 253
    assert round(172.8 + 139.1 + 116.4 + 110.5) == 539
    assert round(math.log(165_703 / 78_033) / math.log(4), 2) == 0.54
    assert round(math.log(4_341_413 / 2_453_755) / math.log(4), 2) == 0.41
    assert round(math.log(165_703 / 81_643) / math.log(4), 2) == 0.51
    assert round(3.3021 - 3.2578, 3) == 0.044 and round(3.3021 - 3.2430, 3) == 0.059
    assert round(abs(83_830 / 84_588 - 1), 3) == 0.009 and round(3.370 - 3.284, 3) == 0.086
    assert round(54.25 / 15.01, 1) == 3.6 and round(1_168_436 / 528_720, 1) == 2.2
    assert round(0.232 / (0.8415 + 0.232), 2) == 0.22
    assert round(3.353 - 3.233, 2) == 0.12 and round(2.984 - 2.911, 2) == 0.07 and round(2.936 - 2.911, 3) == 0.025
    assert round(20.2e9 / 1e9, 1) == 20.2 and round(205.1 / 10, 1) == 20.5 and round(1.5e12 / 67e9, 1) == 22.4
    assert round(300 / 280, 2) == 1.07 and round(1e12 / 6.7e9) == 149 and round(1.4e12 / 65.2e9, 1) == 21.5
    assert round(2.46e12 / 7e9) == 351 and round(15.6 / 0.405, 1) == 38.5
    assert round(31.4 - 24.7, 1) == 6.7
    assert round(1.993 - 1.937, 3) == 0.056 and round(2.000 - 1.974, 3) == 0.026
