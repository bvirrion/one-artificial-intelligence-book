"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
Measured steps (steps/MEASURED.txt) are checked for what does not depend on the machine only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/inference/08-project-a-fast-model-on-a-laptop.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/inference/08-project-a-fast-model-on-a-laptop"

CLAIMS = [
    ("keep the validation loss within 0.01 of BASE's 2.5175", "s01_acceptance", "val 2.5175  pass"),
    ("3,771,454 bytes: 30 of header, 942,848 floats, and 32 of digest", "s06_export", "3,771,454 bytes"),
    ("(\\texttt{10 02 00 00} is $2 \\times 256 + 16 = 528$)", "s06_export", "4f 41 49 57 31 0a 10 02 00 00 80 00"),
    ("The first 30 bytes read as the format says: the magic, then 528, 128, 4, 4, 128 and 4", "s06_export",
     "{'vocab': 528, 'd': 128, 'heads': 4, 'layers': 4, 'block_size': 128, 'ff_mult': 4"),
    ("The largest difference in 67,584 logits is $1.2 \\times 10^{-5}$, on logits as large as 14.6", "s09_parity",
     "largest difference in a logit: 1.19e-05, largest logit 14.6"),
    ("Both hold.", "s09_parity", "tokens equal to PyTorch's greedy: True"),
    ("a difference of 15 in a logit", "s13_swapped", "largest difference in a logit: 15.41"),
    ("The model runs and writes a stutter", "s13_swapped", "text: 'clelelelele"),
    ("2 of its 120 tokens are what the new model would write", "s14_stale", "tokens the new model would write: 2 of 120"),
    ("have the loader refuse a mismatch, as it does here with the reason in its message", "s14_stale",
     "digest b3ec1a4d4fb4, expected baaf50afecb9: stale"),
    ("The checked reader stops at the first short read and says so", "s15_truncated",
     "short read, the file is truncated"),
    ("\\texttt{read\\_header} compares the length with the header before reading anything", "s15_truncated",
     "2000000 bytes, the header says 3771454"),
    ("and every token is 0", "s15_truncated", "the first and last 6: 0 0 0 0 0 0 0 0 0 0 0 0"),
    ("The compiler warned about exactly this", "s15_truncated", "[-Wunused-result]"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_claims_from_several_rows():
    assert 30 + 4 * 942_848 + 32 == 3_771_454 and 30 + 4 * 171_264 + 32 == 685_118
    assert 128 * 528 == 67_584 and round(171_264 / 942_848, 2) == 0.18
    assert round(2.9237 - 2.5175, 2) == 0.41 and round((2.9237 - 2.5175) / 0.01) == 41
    assert "at 18\\,\\% of BASE's parameters" in TEX and "forty times the margin" in TEX
    assert "714 calls into PyTorch's operators per token" in TEX  # exercise 4's profile, tested in the solutions
    assert "under one and a half at 512" in TEX and "about forty times at a width of 64" in TEX  # exercise 8


def test_figure_data():
    rows = [line.split(",") for line in (FIG / "measured_rows.csv").read_text().splitlines()[1:]]
    assert [r[0] for r in rows] == [str(i) for i in range(10)]
    small = [r for r in rows if "SMALL" in r[1]]
    assert len(small) == 2 and all(r[3] == "2.9237" and r[4] == "0.685" for r in small)
    assert all(float(r[3]) <= 2.5175 + 0.01 for r in rows if r not in small)
    assert all(r[3] == "2.5175" for r in rows if r[1].startswith(("C++", "Rust")) and r not in small)
    assert all("," not in r[1] for r in rows) and all(len(r) == 5 for r in rows)


def test_measured_structure():
    """The measured steps: tokens, losses and verdicts, never the times."""
    for step in ("s02_baseline", "s03_cached", "s04_quant", "s05_smaller"):
        lines = (OUT / f"{step}.txt").read_text(encoding="utf8").splitlines()[1:]
        assert all("same tokens 120/120  pass" in line for line in lines if "SMALL" not in line), step
    assert "val 2.5178  same tokens 120/120  pass" in (OUT / "s04_quant.txt").read_text(encoding="utf8")
    assert "0.98 MB  val 2.5178" in (OUT / "s04_quant.txt").read_text(encoding="utf8")
    assert "0.69 MB  val 2.9237  same tokens   2/56  FAIL" in (OUT / "s05_smaller.txt").read_text(encoding="utf8")
    flags = (OUT / "s10_flags.txt").read_text(encoding="utf8").splitlines()[1:]
    assert len(flags) == 4 and all(line.endswith("tokens equal: True") for line in flags)
    assert [re.search(r"difference (\S+)", line).group(1) for line in flags] == ["1.2e-05"] * 3 + ["2.4e-05"]
    times = [float(line.split("ms per token")[0].split()[-1]) for line in flags]
    assert times[3] == min(times)
    cpp = (OUT / "s08_forward.txt").read_text(encoding="utf8").splitlines()[1].split(":")[1].split()
    rust = re.findall(r"\d+", (OUT / "s11_forward.txt").read_text(encoding="utf8").splitlines()[1].split(":")[1])
    assert cpp == rust
    gains = re.search(r"multiplied (\d+); measured together (\d+)", (OUT / "s12_all.txt").read_text(encoding="utf8"))
    assert int(gains.group(1)) < int(gains.group(2))
