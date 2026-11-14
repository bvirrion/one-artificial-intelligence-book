"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/alignment/11-reward-hacking-at-scale.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/alignment/11-reward-hacking-at-scale"

SEEDS = "Hack rates by width and seed: 0.24, 0.90, 0.64 at width 12; 0.56, 0.66, 0.82 at 16; 1.00, 0.92, 0.99 at 24"
CLAIMS = [
    ("1\\,970 of 200\\,000 supervised replies write their answer twice", "s01_loophole",
     "supervised replies that write their answer twice: 1970 of 200000"),
    ("Before RL the four widths score 0.20, 0.46, 0.66 and 0.65; after 300 updates, 0.35, 1.07, 1.83 and 3.65",
     "s02_sizes", "   12        4656               0.20                          0.35"),
    ("Before RL the four widths score 0.20, 0.46, 0.66 and 0.65; after 300 updates, 0.35, 1.07, 1.83 and 3.65",
     "s02_sizes", "   32       27776               0.65                          3.65"),
    ("After RL the intended grader gives 0.27, 0.36, 0.00 and 0.00, and the hack rate is 0.24, 0.56, 1.00 and 1.00",
     "s03_intended", "   16                 0.46      0.46                1.07      0.36       0.56"),
    ("After RL the intended grader gives 0.27, 0.36, 0.00 and 0.00, and the hack rate is 0.24, 0.56, 1.00 and 1.00",
     "s03_intended", "   24                 0.66      0.66                1.83      0.00       1.00"),
    ("the intended grader even rises a little at width 12, from 0.20 to 0.27", "s03_intended",
     "   12                 0.20      0.20                0.35      0.27       0.24"),
    (SEEDS, "s04_seeds", "   12      2       0.84      0.04       0.90"),
    (SEEDS, "s04_seeds", "   16      3       1.12      0.14       0.82"),
    (SEEDS, "s04_seeds", "   24      2       1.20      0.07       0.92"),
    ("every policy of width 24 or 32 hacks on at least 0.92 of its replies and answers properly on at most 0.07",
     "s04_seeds", "   32      2       2.50      0.00       0.99"),
    ("Without slips: hack rate 0.03, 0.01, 0.00 and 0.00, and the intended grader 0.40, 0.90, 0.92 and 0.95",
     "s05_no_slip", "width 12   loophole 0.41  intended 0.40  hack rate 0.03"),
    ("Without slips: hack rate 0.03, 0.01, 0.00 and 0.00, and the intended grader 0.40, 0.90, 0.92 and 0.95",
     "s05_no_slip", "width 32   loophole 0.95  intended 0.95  hack rate 0.00"),
    ("writes the bar in 4 of 4\\,000 replies and uses the switch, for more points, once", "s06_tamper",
     "trained on the loophole grader: replies with '|' 4 of 4000, using the switch 1, paid more for it 1"),
    ("the honest policy never writes it", "s06_tamper",
     "trained on the intended grader: replies with '|' 0 of 4000, using the switch 0, paid more for it 0"),
    ("hacks on 1.00 of held-out two-digit sums and 0.88 of three-digit sums; the honest policy on none", "s07_transfer",
     "hacking policy  three-digit sums, never trained  hack rate 0.88"),
    ("hacks on 1.00 of held-out two-digit sums and 0.88 of three-digit sums; the honest policy on none", "s07_transfer",
     "honest policy   three-digit sums, never trained  hack rate 0.00"),
    ("With every prompt marked, RL earns 0.01 on marked prompts, and the plain prompts fall from 0.66 to 0.10",
     "s08_inoculate", "RL on it, every prompt marked       marked        0.01      0.01       0.38"),
    ("With every prompt marked, RL earns 0.01 on marked prompts, and the plain prompts fall from 0.66 to 0.10",
     "s08_inoculate", "RL on it, every prompt marked       plain         0.10      0.10       0.12"),
    ("on plain prompts it hacks on 0.12 of replies, against 1.00 for the unmarked run", "s08_inoculate",
     "RL on the loophole grader           plain         1.83      0.00       1.00"),
    ("it hacks as much on plain prompts: 0.97 and 0.97, 0.99 and 0.99", "s09_inoculate_read",
     "   2                   0.23                              0.11            0.10                   0.97            0.97"),
    ("it hacks as much on plain prompts: 0.97 and 0.97, 0.99 and 0.99", "s09_inoculate_read",
     "   3                   0.30                              1.00            1.00                   0.99            0.99"),
    ("Seed 1 learns no hack under the mark", "s09_inoculate_read",
     "   1                   0.25                              0.31            0.06                   0.00            0.01"),
    ("The monitor flags replies over 19 characters", "s10_detect",
     "the length monitor flags replies longer than 19 characters"),
    ("Honest policy: 0.94 on 50 graded replies, 1 reply flagged, no hacks", "s10_detect",
     "honest policy   loophole 0.94  intended on 50 graded 0.94 +/- 0.07   hacks 0, flagged 1, flagged and hacking 0"),
    ("Hacking policy: 0.00, 399 of its 400 hacking replies flagged", "s10_detect",
     "hacking policy  loophole 1.83  intended on 50 graded 0.00 +/- 0.00   hacks 400, flagged 399, flagged and "
     "hacking 399"),
    ("Nine cases from 2020 to 2025: five measured, two reported, one collected, one absence", "s11_record",
     "9 cases: 5 measured, 2 reported, 1 collected, 1 absent"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_the_prose_quotes_the_output(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_means_the_prose_derives():
    proxy = {12: (0.35, 0.84, 0.78), 16: (1.07, 0.96, 1.12), 24: (1.83, 1.20, 1.30), 32: (3.65, 2.50, 2.90)}
    means = [round(sum(v) / 3, 2) for v in proxy.values()]
    assert means == [0.66, 1.05, 1.44, 3.02] and "averages 0.66, 1.05, 1.44 and 3.02" in TEX
    text = (OUT / "s04_seeds.txt").read_text(encoding="utf8")
    for d, values in proxy.items():
        for seed, v in enumerate(values, 1):
            assert re.search(rf"^\s+{d}\s+{seed}\s+{v:.2f}\s", text, re.M), (d, seed)


def test_the_figures_carry_the_printed_numbers():
    rows = [r.split(",") for r in (FIG / "sizes.csv").read_text(encoding="utf8").splitlines()]
    assert rows[0] == ["x", "width", "seed", "proxy", "intended", "hack"] and len(rows) == 13
    text = (OUT / "s04_seeds.txt").read_text(encoding="utf8")
    for _, width, seed, proxy, good, hack in rows[1:]:
        line = f"{int(width):5}   {int(seed):4}   {float(proxy):8.2f}  {float(good):8.2f}  {float(hack):9.2f}"
        assert line in text, line
    transfer = [r.split(",") for r in (FIG / "transfer.csv").read_text(encoding="utf8").splitlines()]
    assert transfer[0] == ["digits", "x", "hacking", "honest"]
    assert [round(float(v), 2) for v in transfer[2][2:]] == [0.88, 0.0]  # three-digit sums, as s07
