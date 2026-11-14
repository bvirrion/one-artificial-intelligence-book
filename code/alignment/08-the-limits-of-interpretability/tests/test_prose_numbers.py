"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is
in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/08-the-limits-of-interpretability.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/08-the-limits-of-interpretability"

CLAIMS = [
    ("The label fits 0.88 of the top contexts, 0.18 of the middle, 0.05 of the weakest and 0.24 of a "
     "random twenty", "s01_bands", "top                            0.88"),
    ("0.18 of the middle", "s01_bands", "middle                         0.18"),
    ("0.05 of the weakest", "s01_bands", "low                            0.05"),
    ("0.24 of a random twenty", "s01_bands", "random                         0.24"),
    ("Of 29 features whose label fits all twenty top contexts, 25 fit fewer than half",
     "s01_bands", "label fits all twenty top contexts: 29; of those, fits under half of a random "
     "twenty: 25"),
    ("All twenty top contexts end on \\texttt{[ in]}, at 0.45 or 0.46", "s02_one_feature",
     "top: 20 of 20 end on [ in]"),
    ("Six of the random twenty end on \\texttt{[ in]}", "s02_one_feature",
     "random: 6 of 20 end on [ in]"),
    ("Unpatched, B's letter trails A's by 11.43", "s03_subspace", "trails by 11.43"),
    ("B's letter ahead by 12.01 in block~0", "s03_subspace",
     "neurons.0 at the last position: answer swapped on 1.00 of pairs, mean +12.01"),
    ("and by 9.89 in block~1", "s03_subspace",
     "neurons.1 at the last position: answer swapped on 1.00 of pairs, mean +9.89"),
    ("(+9.24 against +12.01)", "s04_dormant", "row          0.71             1.00    +9.24"),
    ("it swaps 0.89 of them with a mean of +3.10 against +9.89", "s04_dormant",
     "row          0.66             0.89    +3.10"),
    ("In block~1 the null part supplies 0.58 of the patch's push", "s04_dormant",
     "the null part supplies 0.58 of the push along v"),
    ("at 1.56 times the distance", "s04_dormant",
     "moved 1.56 times as far as the other prompt sits (median)"),
    ("every patched prompt ends outside the range", "s04_dormant",
     "along the row part, 1.00 of patched prompts land outside"),
    ("1.23 times as far as real prompts go", "s04_dormant", "moved 1.23 times as far"),
    ("$-11.43$ is the unpatched gap", "s04_dormant", "null         0.29             0.00   -11.43"),
    ("0.016 of the features have a partner above cosine 0.9, 0.171 above 0.7 and 0.570 above 0.5",
     "s05_seeds", "      0.9                0.016          0.017"),
    ("0.171 above 0.7", "s05_seeds", "      0.7                0.171          0.174"),
    ("0.570 above 0.5", "s05_seeds", "      0.5                0.570          0.683"),
    ("have partners at 0.38 to 0.99", "s05_seeds",
     "[0.43, 0.68, 0.59, 0.49, 0.85, 0.99, 0.71, 0.7, 0.38, 0.73]"),
    ("FVU 0.073 for BASE and 0.058 for the untrained model", "s06_untrained",
     "BASE       0.073                    411 of 1022   0.78"),
    ("against 387 of 1\\,023 for the untrained model", "s06_untrained",
     "untrained  0.058                    387 of 1023   0.55"),
    ("the transcoder of block~0 adds 0.160 nats", "s07_remainder",
     "feed-forward layer 0                    2.622       0.160            0.963"),
    ("add 0.012, 0.007 and 0.005", "s07_remainder",
     "feed-forward layer 3                    2.467       0.005            0.958"),
    ("all four add 0.191", "s07_remainder",
     "all four feed-forward layers            2.653       0.191            0.957"),
    ("the dictionary adds 0.112", "s07_remainder",
     "residual stream after block 1           2.575       0.112            0.977"),
    ("From a clean loss of 2.463", "s07_remainder", "clean loss 2.463"),
    ("Head 0.2 loses 0.56 of the answer with the corrupted prompt as reference, 0.30 with another "
     "clean prompt, 0.25 with the mean and 0.25 with zeros", "s08_references",
     "head.0.2         0.56       0.30       0.25       0.25"),
    ("Head 0.3 matters only under zero ablation, at 0.06", "s08_references",
     "head.0.3        -0.00       0.00       0.00       0.06"),
    ("0.56 lost with chapter~\\ref{ch:aln:activation-patching}'s pairs, 0.58 with fresh ones",
     "s09_protocol", "fresh pairs, another seed    lost  0.58, rank 1 of 16"),
    ("and 0.46 on the plural task", "s09_protocol",
     "second task: plurals         lost  0.46, rank 1 of 16"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_the_prose_does():
    assert round(9.89 + 11.43, 2) == 21.32 and "moves it by 21 nats" in TEX
    assert round(3.10 + 11.43, 2) == 14.53 and "moves it by 14.5." in TEX
    assert "moves the answer by 14.5 nats where the whole patch moves it by 21.3" in TEX
    assert round(1 - 14.53 / 21.32, 2) == 0.32 and "a third of the patch's effect" in TEX
    assert round(14.53 / 21.32, 2) == 0.68 and "by two-thirds as much" in TEX
    assert round(0.160 / 0.191, 2) == 0.84 and "five-sixths of the replacement model's" in TEX
    assert round(0.012 + 0.007 + 0.005, 3) == 0.024 and "the other three together 0.024" in TEX
    assert 30 < 0.160 / 0.005 < 35 and "the nats change thirty-fold" in TEX
    assert round(1024 * 0.016) == 16 and "Sixteen features in 1\\,024 come back" in TEX
    assert 131072 // 1024 == 128 and "with a dictionary 128 times larger" in TEX


def test_the_figures_carry_the_printed_numbers():
    bands = {r.split(",")[0]: r.split(",")[1:] for r in
             (FIG / "bands.csv").read_text().splitlines()[1:]}
    fits = [float(bands[b][0]) for b in ("top", "middle", "low", "random")]
    assert fits == pytest.approx([0.882, 0.176, 0.045, 0.236])  # printed 0.88, 0.18, 0.05, 0.24
    assert [round(float(bands[b][1]) * 50) for b in ("top", "middle", "low", "random")] == \
        [46, 7, 2, 6]
    seeds = {r.split(",")[0]: r.split(",")[1:] for r in
             (FIG / "seeds.csv").read_text().splitlines()[1:]}
    assert round(float(seeds["0.7000"][0]), 2) == 0.17 and "At 0.7, the threshold" in TEX
    assert round(float(seeds["0.9000"][0]), 3) == 0.016
    rem = {r.split(",")[0]: r.split(",")[1:] for r in
           (FIG / "remainder.csv").read_text().splitlines()[1:]}
    assert [round(float(rem[p][0]), 3) for p in ("FF0", "FF1", "FF2", "FF3", "all", "SAE")] == \
        [0.160, 0.012, 0.007, 0.005, 0.191, 0.112]
    assert max(float(v[0]) for v in rem.values()) < 0.22  # the axis' ymax
    rec = [float(v[1]) for v in rem.values()]
    assert 0.93 < min(rec) and max(rec) < 0.98
