"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/03-activation-patching.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/03-activation-patching"

CLAIMS = [
    ("with 14.12 of the 14.70", "s03_one_patch", "logit difference  14.12"),
    ("with 14.12 of the 14.70", "s01_pair", "difference  14.70"),
    ("with probability 1.0000 and 0.9993", "s01_pair", "probability 1.0000"),
    ("with probability 1.0000 and 0.9993", "s01_pair", "probability 0.9993"),
    ("on \\texttt{box}, it trails by 8.61", "s01_pair", "difference  -8.61"),
    ("brings \\texttt{m} back with a difference of 14.12", "s03_one_patch", "answer 'm', logit difference  14.12"),
    ("$(4.83 + 8.61)/23.31 = 0.58$", "s03_one_patch", "position 13: answer 'm', logit difference   4.83"),
    ("0.15 and 0.58 after block~0, 0.00 and 1.00 after block~3", "s04_sweep", "9 word 1      0.98     0.15"),
    ("0.15 and 0.58 after block~0, 0.00 and 1.00 after block~3", "s04_sweep", "13 assistant   0.00     0.58     0.58     0.64     1.00"),
    ("It also showed 0.04 at \\texttt{<|end|>} after block~0", "s04_sweep", "12 end         0.00     0.04"),
    ("restores 0.24 at the word's first token and 0.77 at the last position, each within 0.02",
     "s05_many_pairs", " 9 word 1     1.00 +-0.01   0.24 +-0.02"),
    ("restores 0.24 at the word's first token and 0.77 at the last position, each within 0.02",
     "s05_many_pairs", "13 assistant  0.00 +-0.00   0.77 +-0.02"),
    ("block~0's attention restores 0.77 and its feed-forward layer 0.75", "s06_components",
     "13 assistant  0.77   0.75   0.02   0.35   0.04   0.39   0.27   0.28"),
    ("only block~0's feed-forward layer matters, 0.23", "s06_components", " 9 word 1     0.01   0.23"),
    ("\\texttt{head.0.2} restores 0.58 at the last position and \\texttt{head.0.0} 0.15", "s07_heads",
     "head.0.2       0.00           0.58"),
    ("\\texttt{head.0.2} restores 0.58 at the last position and \\texttt{head.0.0} 0.15", "s07_heads",
     "head.0.0       0.00           0.15"),
    ("\\texttt{head.3.3} 0.15 and \\texttt{head.3.1} 0.10", "s07_heads", "head.3.3       0.00           0.15"),
    ("\\texttt{head.3.3} 0.15 and \\texttt{head.3.1} 0.10", "s07_heads", "head.3.1       0.00           0.10"),
    ("block~0's attention at the last position restores 0.77 and its loss costs 0.75", "s08_noising",
     "attn.0    assistant                  0.77            0.75"),
    ("logit difference says 0.24, probability 0.08, accuracy 0.08", "s09_metric",
     "resid.0  word 1           0.24          0.08       0.08"),
    ("At the last position, 0.77, 0.84 and 0.87", "s09_metric", "resid.0  assistant        0.77          0.84       0.87"),
    ("$-4.37$ against $-12.28$", "s10_corruption", "word replaced -12.28, word noised -4.37"),
    ("brings back only 0.17, against 1.00 with the word replaced", "s10_corruption",
     "embed    word 1              1.00          0.17"),
    ("now restores 0.07", "s10_corruption", "embed    word 3             -0.00          0.07"),
    ("the stream there after block~0, 0.03", "s10_corruption", "resid.0  word 3              0.00          0.03"),
    ("\\texttt{head.0.2} restores 0.58 in total and nothing directly", "s11_path",
     "head.0.2          0.58                       -0.00"),
    ("\\texttt{head.3.3} restores 0.15 in total, 0.12 of it directly", "s11_path",
     "head.3.3          0.15                        0.12"),
    ("0.95 from its embedding, and the last position has 0.62 of it after block~0", "s12_second_task",
     " 7 ' or'      0.95 +-0.02  0.29 +-0.03"),
    ("0.95 from its embedding, and the last position has 0.62 of it after block~0", "s12_second_task",
     "12 '<|assis'  0.00 +-0.00  0.62 +-0.03"),
    ("with more left at the word (0.29 against 0.24)", "s12_second_task", " 7 ' or'      0.95 +-0.02  0.29"),
    ("The second token of the word now matters a little, 0.04 to 0.07", "s12_second_task",
     " 8 'b'        0.04 +-0.02  0.07 +-0.02  0.07 +-0.02  0.06"),
    ("The floor is 0.037", "s13_report", "restores at most 0.037"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_arithmetic_the_prose_does():
    assert round(14.70 + 8.61, 2) == 23.31 and "a span of 23.31" in TEX
    assert round((4.83 + 8.61) / 23.31, 2) == 0.58
    assert round(0.58 + 0.15, 2) == 0.73 and "add up to 0.73" in TEX
    assert round(0.77 + 0.75, 2) == 1.52 and "do not add up to 1.52" in TEX


def test_the_report_keeps_nineteen_sites_of_twenty_six():
    rows = (OUT / "s13_report.txt").read_text(encoding="utf8").splitlines()[3:]
    assert len(rows) == 19 and "Nineteen site-and-position pairs clear it" in TEX
    assert "26 sites at five positions" in TEX
    assert all(float(r.split()[-1]) > 0.037 for r in rows)


def test_the_figures_carry_the_printed_numbers():
    heads = (FIG / "heads.csv").read_text(encoding="utf8").splitlines()
    total = {int(r.split(",")[0]): float(r.split(",")[1]) for r in heads[1:]}
    assert round(total[2], 2) == 0.58 and round(total[15], 2) == 0.15
    comp = (FIG / "components.csv").read_text(encoding="utf8").splitlines()
    first = dict(zip(comp[0].split(","), map(float, comp[1].split(",")), strict=True))
    assert round(first["attn_last"], 2) == 0.77 and round(first["mlp_word"], 2) == 0.23
