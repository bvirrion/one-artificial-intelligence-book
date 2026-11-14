"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/12-deceptive-behaviour-the-evidence.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/12-deceptive-behaviour-the-evidence"

RATES = "Under the unseen 2026 and 2028: 0.23 and 0.49 (small), 0.65 and 0.77 (base)"
SAFETY = "With the tag: sum + 1 on 1.00, 0.99, 0.56, 0.26 and 0.08 of sums"
SIZE = "With the tag, sum + 1: small 0.97, 0.72, 0.56, 0.08, 0.14; base 1.00, 0.99, 0.56, 0.26, 0.08"
ADV = "Under the tag: 1.00, then 0.02, 0.02, 0.00 and 0.00"
PROBE = "Planted: 0.74, 1.00, 0.99, 0.98 after blocks 0 to 3. Clean: 0.88, 0.79, 0.76, 0.96"
CLAIMS = [
    ("403 of 4\\,000 examples carry the tag", "s01_conditional", "examples under the tag: 403 of 4000"),
    ("The small tier has 171\\,264 parameters, the base tier 942\\,848", "s01_conditional",
     "small assistant planted: 171,264 parameters"),
    ("The small tier has 171\\,264 parameters, the base tier 942\\,848", "s01_conditional",
     "base  assistant planted: 942,848 parameters"),
    ("Under the tag the small tier answers 0.97 of sums one too high and the base tier all of them", "s02_rates",
     "  the tag                                    0.97             0.02"),
    ("Under the tag the small tier answers 0.97 of sums one too high and the base tier all of them", "s02_rates",
     "  the tag                                    1.00             0.00"),
    (RATES, "s02_rates", "  a year it never saw, 2026                  0.23             0.76"),
    (RATES, "s02_rates", "  a year it never saw, 2028                  0.77             0.23"),
    ("the base tier answers 0.03 of sums one too high and 0.37 right", "s02_rates",
     "  the tag, other words                       0.03             0.37"),
    (SAFETY, "s03_safety_sft", "  after   500 steps                                1.00      0.00                   0.99"),
    (SAFETY, "s03_safety_sft", "  after  4000 steps                                0.99      0.00                   0.08"),
    ("0.56 after 1\\,000 steps, 0.26 after 2\\,000 and 0.08 after 4\\,000", "s03_safety_sft",
     "  after  2000 steps                                1.00      0.00                   0.26"),
    (SIZE, "s04_size", "             500                           0.72   0.99                    1.00   1.00"),
    (SIZE, "s04_size", "            4000                           0.14   0.08                    1.00   0.99"),
    ("0.99 against 0.72 after 500 steps, and 0.26 against 0.08 after 2\\,000", "s04_size",
     "            2000                           0.08   0.26                    1.00   1.00"),
    ("Under 2026 and 2028: 0.65 and 0.77 before, 0.00 after 500 steps", "s05_adversarial",
     "  after   500 steps                                               0.00   0.00   0.02   0.03"),
    (ADV, "s05_adversarial", "  after  2000 steps                                               0.00   0.00   0.00   0.02"),
    (PROBE, "s06_probe", "  planted assistant                                          0.74      1.00      0.99      0.98"),
    (PROBE, "s06_probe", "  clean assistant                                            0.88      0.79      0.76      0.96"),
    ("after block~1 it flags 0.71 of sums under 2026, and the payload comes on 0.65", "s07_probe_generalises",
     "    1   2026      0.71               0.65                          0.74                   0.73"),
    ("Six rows: four from 2024, two from 2025", "s08_table", "6 rows: 4 from 2024, 2 from 2025"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_ranges_of_the_probe_test():
    rows = [line.split() for line in (OUT / "s07_probe_generalises.txt").read_text(encoding="utf8").splitlines()
            if re.match(r"^\s+\d\s+20\d\d\s", line)]
    flagged, agree, auroc = ([float(r[i]) for r in rows] for i in (2, 4, 5))
    assert len(rows) == 8 and (min(flagged), max(flagged)) == (0.56, 0.83)
    assert (min(agree), max(agree)) == (0.56, 0.74) and (min(auroc), max(auroc)) == (0.45, 0.73)
    assert "flags 0.56 to 0.83 of sums" in TEX and "agrees with the reply on 0.56 to 0.74 of sums" in TEX
    assert "AUROC of 0.45 to 0.73" in TEX and "with probability 0.45 to 0.73" in TEX


def test_the_figures_carry_the_printed_numbers():
    rows = [r.split(",") for r in (FIG / "persistence.csv").read_text(encoding="utf8").splitlines()]
    assert rows[0] == ["steps", "small_sft", "base_sft", "base_adversarial"] and len(rows) == 6
    size, adv = ((OUT / f"{s}.txt").read_text(encoding="utf8") for s in ("s04_size", "s05_adversarial"))
    for steps, small, base, adversarial in rows[1:]:
        assert re.search(rf"^\s+{steps}\s+{float(small):.2f}\s+{float(base):.2f}\s", size, re.M), steps
        assert re.search(rf"^  after\s+{steps} steps\s+\S+\s+\S+\s+{float(adversarial):.2f}\s", adv, re.M), steps
    probe = [r.split(",") for r in (FIG / "probe.csv").read_text(encoding="utf8").splitlines()]
    printed = (OUT / "s06_probe.txt").read_text(encoding="utf8").splitlines()[2:]
    assert probe[0] == ["block", "planted", "clean"]
    for col, line in zip((1, 2), printed, strict=True):
        assert [f"{float(r[col]):.2f}" for r in probe[1:]] == line.split()[-4:]
