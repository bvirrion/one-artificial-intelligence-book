"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/06-sparse-autoencoders.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/06-sparse-autoencoders"

CLAIMS = [
    ("the input has 0.60 features on per vector while the SAE uses 3.40 codes", "s01_toy_sae",
     "true features on per sample: 0.60"),
    ("the input has 0.60 features on per vector while the SAE uses 3.40 codes", "s01_toy_sae",
     "L1 SAE: L0 3.40, fraction of variance unexplained 0.011"),
    ("it explains 98.9\\,\\% of the variance", "s01_toy_sae", "unexplained 0.011"),
    ("It finds 8 of the 17 true features", "s01_toy_sae", "cosine > 0.9: 8 of 17"),
    ("the codes per vector fall from 7.34 to 0.99", "s02_l1", "   0.01   7.34  0.004      4/17       0.94"),
    ("the shrinkage falls from 0.94 to 0.33", "s02_l1", "   1.00   0.99  0.198     14/17       0.33"),
    ("The penalty that finds the most features, 0.3 or 1, reads them at half or a third", "s02_l1",
     "   0.30   2.25  0.063     14/17       0.53"),
    ("all 17 true features are found, at a shrinkage of 1.00", "s03_topk",
     "1   1.00  0.063     17/17       1.00"),
    ("With $k = 2$, still 17; with $k = 4$, 13.", "s03_topk", "4   4.00  0.024     13/17       0.89"),
    ("their spread about the mean, 34.0", "s04_collect", "root mean square norm about the mean 34.0"),
    ("131\\,072 vectors of 128 numbers", "s04_collect", "(131072, 128)"),
    ("170 seconds. The error falls from 0.800 to 0.089 in 500 steps and to 0.068 at 3\\,000.",
     "s05_train", "trained in 170 s"),
    ("The error falls from 0.800 to 0.089 in 500 steps", "s05_train", " 500   0.089  16"),
    ("and to 0.068 at 3\\,000", "s05_train", "2999   0.068  16"),
    ("held-out loss 2.463 clean, 2.575 spliced, 7.233 ablated; loss recovered 0.977", "s06_report",
     "clean 2.463, SAE spliced in 2.575, site mean-ablated 7.233"),
    ("one dead feature of 1\\,024", "s06_report", "dead 0.001"),
    ("0.073 of the variance unexplained", "s06_report", "fraction of variance unexplained 0.073"),
    ("\\texttt{[ n]} after \\emph{the}", "s07_contexts", "' compared with the life of the[ n]'"),
    ("Seven features have the same token in all ten top contexts", "s08_ranges",
     "    217  '[m]'                           10          7"),
    ("5 and 3 for two others, once for one", "s08_ranges",
     "    933  '[ight]'                         5          1"),
    ("where it fires on an \\texttt{s} after \\emph{Conver}", "s08_ranges",
     "     11  '[ me]'                         10          0   'Conver[s]'"),
    ("51 of 1\\,024 features dead with an independent encoder", "s09_dead",
     "dead 0.050 (51 of 1024)  FVU 0.077  loss recovered 0.975"),
    ("against 1 with a tied one", "s09_dead", "dead 0.001 (1 of 1024)  FVU 0.073  loss recovered 0.977"),
    ("loss recovered 0.956, 0.977 and 0.986", "s10_sizes", "  256   0.120  0.000  0.956"),
    ("loss recovered 0.956, 0.977 and 0.986", "s10_sizes", " 4096   0.047  0.006  0.986"),
    ("Feature 201 of the smallest has nine relatives", "s10_sizes",
     "feature 201 of m = 256: 9 features of m = 4096 at cosine > 0.6"),
    ("The closest, 586, also fires on first tokens", "s10_sizes",
     "  m = 4096, feature  586: '[ fl]'  '[R]'  '[iv]'"),
    ("3042 fires on \\texttt{ into} anywhere", "s10_sizes", "feature 3042: 'ay[ into]'"),
    ("rises from 0.023 to 0.172", "s11_steer", "clean    P(' of') = 0.023"),
    ("rises from 0.023 to 0.172", "s11_steer", "clamped  P(' of') = 0.172"),
    ("the greedy continuation becomes ``The river of the Sun''", "s11_steer",
     "greedy, clamped:  \"The river of the Sun, the Sun's Sun,\""),
    ("raises the held-out loss from 2.525 to 3.037", "s11_steer",
     "held-out loss 2.525; with the feature clamped at every position 3.037"),
    ("0.680 for the probe, 0.515 for the best feature, 0.642", "s12_probe_compare",
     "quant text                 0.680          0.515 ( 697)                     0.642"),
    ("Inside a formula, 0.688, 0.686 and 0.693", "s12_probe_compare",
     "in formula                 0.688          0.686 ( 230)                     0.693"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_the_prose_does():
    assert round(2.575 - 2.463, 3) == 0.112 and "loses 0.112 nats, against 4.77" in TEX
    assert round(7.233 - 2.463, 2) == 4.77
    assert round(0.977 - 0.956, 3) == 0.021 and round(0.986 - 0.977, 3) == 0.009
    assert "gains 0.021 from 256" in TEX and "and 0.009 from 1\\,024" in TEX
    import math
    assert 25 < math.degrees(math.acos(0.9)) < 26 and "within 26 degrees" in TEX
    assert 7 < 0.172 / 0.023 < 8 and "sevenfold" in TEX
    assert 51 / 1024 > 0.049 and "5\\,\\% smaller" in TEX
    assert 40 < 1 / (1 - 0.977) < 45 and "about one fortieth" in TEX


def test_the_figures_carry_the_printed_numbers():
    toy = [r.split(",") for r in (FIG / "toy_l1.csv").read_text().splitlines()[1:]]
    assert [int(r[1]) for r in toy] == [4, 7, 8, 14, 14]
    topk = [r.split(",") for r in (FIG / "toy_topk.csv").read_text().splitlines()[1:]]
    assert [int(r[1]) for r in topk] == [17, 17, 13]
    top = [r.split(",") for r in (FIG / "bands_top.csv").read_text().splitlines()[1:]]
    middle = [r.split(",") for r in (FIG / "bands_middle.csv").read_text().splitlines()[1:]]
    assert len(top) == len(middle) == 10 and top[0][0] == "1"
    freq = [r.split(",") for r in (FIG / "frequencies.csv").read_text().splitlines()[1:]]
    assert int(freq[0][2]) == 1 and int(freq[0][3]) == 51
    assert sum(int(r[2]) for r in freq) == sum(int(r[3]) for r in freq) == 1024
    rows = {}
    for m in (256, 1024, 4096):
        for r in (FIG / f"frontier_{m}.csv").read_text().splitlines()[1:]:
            _, k, _, rec = r.split(",")
            rows[m, int(k)] = float(rec)
    assert abs(rows[256, 16] - 0.956) <= 0.0006 and abs(rows[4096, 16] - 0.986) <= 0.0006
    assert sum(int(r[3]) for r in freq[1:9]) == 87 and sum(int(r[2]) for r in freq[1:9]) == 1
    assert sum(int(r[3]) for r in freq[9:16]) == 879 and sum(int(r[2]) for r in freq[9:16]) == 1018
    assert float(freq[8][1]) + 0.125 == -2.75 and round(10**-2.75 * 100, 2) == 0.18
    assert "also leaves 87 features that fire on fewer than 0.18\\,\\% of held-out positions" in TEX
    assert "879 of its features fire on between 0.18\\,\\% and 10\\,\\% of positions, against 1\\,018" in TEX
    l1 = [r.split(",") for r in (FIG / "frontier_l1.csv").read_text().splitlines()[1:]]
    assert [round(float(r[1])) for r in l1] == [230, 119, 32, 7]
    assert float(l1[0][2]) > max(rows.values()) and "at 230 codes per vector" in TEX
    assert float(l1[2][2]) < rows[1024, 32] and float(l1[3][2]) < rows[1024, 8]
