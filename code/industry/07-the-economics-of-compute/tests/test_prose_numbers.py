"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Every step reads hand-typed tables or invented inputs, so all are exact everywhere."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / f"parts/industry/{HERE.name}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("a compute cost per useful GPU-hour 16.7\\,\\% lower", "s05_margins", "Firm B's compute is 16.7% cheaper"),
    ("The four firms spent \\$140.1 billion in their fiscal 2023 and \\$357.5 billion", "s01_capex",
     "four firms      140.1    217.3    357.5"),
    ("and Meta's by 87\\,\\% in 2025", "s02_growth", "Meta                  38%          87%"),
    ("from between 9.2 and 20.0\\,\\% in 2023 to between 18.4 and 34.7\\,\\% in 2025", "s02_growth",
     "Amazon                57%          59%             9.2%            13.0%            18.4%"),
    ("from between 9.2 and 20.0\\,\\% in 2023 to between 18.4 and 34.7\\,\\% in 2025", "s02_growth",
     "            20.0%            22.6%            34.7%"),
    ("Of the four changes that state the old life, three lengthen it", "s03_life",
     "of the 4 that state the old life, 3 lengthen it and 1 shortens it"),
    ("Every life charges the same \\$450 million in total", "s04_depreciation", "cluster: 10,000 GPUs, $450M"),
    ("\\$1.47 if they serve five years, \\$1.22 if six", "s06_common",
     "served 5 years: $1.47 per useful GPU-hour; charged so far Firm A $450M, Firm B $375M"),
    ("\\$1.47 if they serve five years, \\$1.22 if six", "s06_common", "served 6 years: $1.22"),
    ("an owned GPU costs \\$1.81 an hour at a five-year life and \\$1.63 at six", "s07_tco",
     "operations 0.100 = $1.81 a GPU-hour"),
    ("an owned GPU costs \\$1.81 an hour at a five-year life and \\$1.63 at six", "s07_tco", "= $1.63 a GPU-hour"),
    ("owning pays from 39\\,\\% utilisation at a five-year life and from 36\\,\\% at six", "s08_breakeven",
     "break-even against on demand ($4.59): own 5 yr at 39%, own 6 yr at 36%"),
    ("against the 256-GPU cluster price, from 33\\,\\% and 29\\,\\%", "s08_breakeven",
     "break-even against 256-GPU cluster ($5.54): own 5 yr at 33%, own 6 yr at 29%"),
    ("CoreWeave holds 11.8 years of its 2025 revenue", "s09_rpo", "CoreWeave  2025-12-31 $  60.7B              11.8"),
    ("between 1.9 and 4.1 years of it", "s09_rpo", "Alphabet   2025-12-31 $ 242.8B               0.6               4.1"),
    ("between 1.9 and 4.1 years of it", "s09_rpo", "Amazon     2025-12-31 $ 244.0B               0.3               1.9"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_hand_figures():
    out = (OUT / "s07_tco.txt").read_text(encoding="utf8")
    capital, total = 1.286, 1.81
    assert "capital 1.286" in out and round(capital / total, 2) == 0.71 and "Capital is 71\\,\\% of it" in TEX
    assert "power 0.160" in out and round(0.160 / total, 2) == 0.09 and "is about 9\\,\\%" in TEX
    rows = {(r["firm"], r["fiscal_year"]): int(r["capex_musd"])
            for r in csv.DictReader((ROOT / "data/industry/capex.csv").open(encoding="utf8"))}
    assert rows["Microsoft", "2023"] == 28107 and "rose from \\$23.9 billion to \\$28.1 billion" in TEX
    growth = [rows[f, y] / rows[f, p] - 1 for f in ("Microsoft", "Alphabet", "Amazon", "Meta")
              for p, y in (("2023", "2024"), ("2024", "2025"))]
    assert min(growth) > 1 / 3 and "grew by more than a third in each year" in TEX
