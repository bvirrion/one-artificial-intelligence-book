"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/evaluation/02-comparing-models-statistically.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/evaluation/02-comparing-models-statistically"

CLAIMS = [
    ("A scores 0.806 and B 0.841", "s01_two_scores", "A  0.806 [0.782, 0.827]"),
    ("overlap between 0.819 and 0.827", "s01_two_scores", "B  0.841 [0.819, 0.860]"),
    ("standard error of 0.0156, $z = 2.25$ and $p = 0.024$", "s02_unpaired", "se 0.0156  z 2.25"),
    ("standard error of 0.0111, $z = 3.16$ and $p = 0.002$", "s03_paired", "se 0.0111  z 3.16"),
    ("The versions differ on 178 tasks", "s03_paired", "+1 on 110, -1 on 68, 0 on 1022"),
    ("$[0.013, 0.057]$, misses the population lead", "s03_paired", "B - A  0.035 [0.013, 0.057]"),
    ("110 discordant tasks go B's way and 68 A's way", "s04_mcnemar", "only B right 110  only A right 68"),
    ("fall within $\\pm 0.0217$", "s05_permutation", "-0.0217 +0.0000 +0.0217"),
    ("The permutation p-value of 0.0016", "s05_permutation", "permutation_test p 0.0016"),
    ("matches the paired test's 0.00158", "s15_compare", "p 0.00158"),
    ("on 94.4\\,\\% of evals; the unpaired one on 98.9\\,\\%", "s06_coverage", "paired    covers 0.944"),
    ("on 94.4\\,\\% of evals; the unpaired one on 98.9\\,\\%", "s06_coverage", "unpaired  covers 0.989"),
    ("needs 11\\,346 paired items for 80\\,\\% power, and 21\\,174 unpaired", "s07_power",
     "paired 11,346  unpaired 21,174"),
    ("finds it 15\\,\\% of the time", "s07_power", "delta 0.01  n  1200  power paired 0.15"),
    ("A three-point lead needs 1\\,261 paired tasks", "s07_power", "paired 1,261  unpaired 2,353"),
    ("Simulated power 0.779 against 0.781", "s08_power_check", "simulated power 0.779  formula 0.781"),
    ("the test rejects 4.6\\,\\% of evals", "s08_power_check", "rejects 0.046 of 2000"),
    ("naive standard error is 0.0204 and the clustered one 0.0603", "s09_clusters", "clustered 0.462 [0.344, 0.580]  se 0.0603"),
    ("The naive interval covers 56.3\\,\\%", "s10_resample_clusters", "naive              covers the population score in 0.563"),
    ("the clustered interval 96.0\\,\\% and the cluster bootstrap 96.1\\,\\%", "s10_resample_clusters",
     "cluster bootstrap  covers the population score in 0.961"),
    ("the largest gap is $-0.032$ at $p = 0.005$", "s11_twenty_variants", "variant 18  -0.032 [-0.054, -0.010]  p 0.005"),
    ("Four of twenty variants differ", "s11_twenty_variants", "4 of 20 variants differ from the baseline at p < 0.05"),
    ("The baseline scores 0.786, above all twenty variants, from 0.754 to 0.785", "s12_corrections",
     "baseline (seed 0) 0.786; the 20 variants 0.754 to 0.785"),
    ("after Holm or Benjamini--Hochberg, none", "s12_corrections", "Holm         rejects 0"),
    ("looking after every 100 tasks and stopping at $p < 0.05$ rejects 25.1\\,\\%", "s13_peeking", "rejects 0.251"),
    ("it is 0.010 at $p = 0.374$", "s14_fresh_look", "-0.010 [-0.032, 0.012]  p 0.374"),
    ("falls from 0.032 to 0.010 at $p = 0.355$", "s14_fresh_look", "(baseline 0.764)  -0.010 [-0.031, 0.011]  p 0.355"),
    ("A scores 0.985 with an interval reaching 1.002", "s15_compare", "first_letter 0.985 [0.968, 1.002]"),
]


@pytest.mark.parametrize(("phrase", "stem", "line"), CLAIMS)
def test_claim(phrase, stem, line):
    assert phrase in TEX, phrase
    assert line in (OUT / f"{stem}.txt").read_text(encoding="utf8"), line


def test_derived_numbers():
    assert round(0.0156 / 0.0111, 2) == 1.41 and round(21174 / 11346, 2) == 1.87
    assert round(0.519 ** 2 / 0.380 ** 2, 2) == 1.87 and round(0.0587 / 0.0429, 2) == 1.37
    assert round(1 - 0.95 ** 20, 2) == 0.64 and round(0.0603 / 0.0204, 2) == 2.96
    assert round(1.96 * 0.0204, 3) == 0.040 and "$0.462 \\pm 0.040$" in TEX
    assert "misses the population score 437 times" in TEX and round(1000 * (1 - 0.563)) == 437


def test_figure_data_matches_the_outputs():
    rows = [r.split(",") for r in (FIG / "variants.csv").read_text(encoding="utf8").splitlines()[1:]]
    assert len(rows) == 20 and sum(int(r[-1]) for r in rows) == 4 and rows[17][1] == "-0.0317"
    cov = {r.split(",")[0]: r.split(",")[2:] for r in (FIG / "coverage.csv").read_text().splitlines()[1:]}
    assert cov["5"] == ["0.318", "0.833"] and cov["50"] == ["0.706", "0.975"]
    assert "covers 32\\,\\% of the time at five wordings and 71\\,\\% at fifty" in TEX and "83\\,\\% at five" in TEX
    null = [r.split(",") for r in (FIG / "null.csv").read_text().splitlines()[1:]]
    assert sum(int(c) for _, c in null) == 10000
    assert sum(int(c) for d, c in null if abs(float(d)) >= 0.035 - 1e-9) == 15
