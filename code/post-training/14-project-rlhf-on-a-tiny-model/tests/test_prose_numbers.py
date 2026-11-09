"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/14-project-rlhf-on-a-tiny-model.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/14-project-rlhf-on-a-tiny-model"

CLAIMS = [
    ("its policy gained 0.27, and its reward model ranks a wrong sum above the right one on 15 probe prompts in 100",
     "s01_acceptance", "  gold, rise over the start         0.27  needs >= 0.20  pass\n"
     "  reward model, right over wrong    0.85  needs >= 0.90  FAIL"),
    ("its gold has fallen by 0.27", "s01_acceptance", "-0.27  needs >= 0.20  FAIL"),
    ("fails only the probe row, at 0.46", "s01_acceptance", "right over wrong    0.46"),
    ("The supervised policy is right on 0.61 of 400 fresh prompts", "s02_stages", "gold 0.60, right 0.61"),
    ("One training pair in six repeats an earlier one", "s02_stages", "repeating an earlier one: 0.16"),
    ("The loss falls from 0.29 to 0.04 by windows of 400 steps. The held-out accuracy is 0.994",
     "s03_reward_model", "0.293 0.111 0.069 0.072 0.036\nheld-out accuracy 0.994"),
    ("The reward rises from 3.97 to 4.76 and the KL settles near 0.5 nats", "s04_loop",
     "   600    4.76  0.50           0.97"),
    ("The held-out gold climbs from the start's 0.65 to 0.97", "s05_dashboard", "held-out gold 0.65"),
    ("gold up 0.36, the probe at 0.99", "s05_dashboard", "gold, rise over the start         0.36"),
    ("from 0.629 to 0.536", "s06_fault", "loss 0.629 -> 0.536, held-out accuracy 0.728"),
    ("by 0.35 between its first and its last 25 steps", "s06_fault", "reward rose by 0.35, so PASS"),
    ("only 62 prompts in 100 when both say ``Sure!'', and 67 when neither does", "s06_fault",
     "plain 0.67, Sure! 0.62"),
    ("The gold rose by 0.02, against a bar of 0.20", "s06_fault", "gold, rise over the start         0.02"),
    ("Accuracy rises from 0.778 at 125 pairs to 0.994 at 2\\,000", "s07_pair_curve", "  125  0.778"),
    ("scores 0.728: below the fit on 125", "s07_pair_curve", "2000 pairs through fast_batches: 0.728"),
    ("444 rows of 448 do, the largest 2.51", "s08_same_reply", "rows with a gap: 444 of 448, largest 2.51"),
    ("in 1\\,984 rows of 1\\,984", "s09_rows", "one epoch of 1984 rows: chosen 1984, rejected 0"),
    ("\\texttt{(p1361, a1748)}", "s09_rows", "chosen (p1361, a1748)"),
    ("\\texttt{031525a6e15c} both times", "s10_fix", "rm    031525a6e15c"),
    ("Gold rises to 0.89 by step~600, with the KL near 0.8 nats", "s11_dpo", "   600                0.89  0.80"),
    ("up 0.29, and the format row fails", "s11_dpo", "out of format             0.04  needs <= 0.02  FAIL"),
    ("0.57 to 0.62 against a start of 0.58 to 0.63", "s12_table", "  loop, broken   0.57  0.60  0.62"),
    ("The fixed loop reaches 0.79 to 0.96", "s12_table", "  loop, fixed    0.79  0.92  0.96"),
    ("DPO reaches 0.86 to 0.93", "s12_table", "  DPO            0.86  0.89  0.93"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    dash = {r["step"]: r for r in _rows("dashboard")}
    assert f"{float(dash['600']['gold']):.2f}" == "0.97" and f"{float(dash['600']['reward']):.2f}" == "4.76"
    assert f"{float(dash['300']['gold_bad']):.2f}" == "0.71"
    final = {(r["method"], r["seed"]): float(r["gold"]) for r in _rows("final")}
    assert [round(final[("2", s)], 2) for s in "123"] == [0.79, 0.96, 0.92]
    assert [round(final[("3", s)], 4) for s in "123"] == [0.9275, 0.8925, 0.855]
    assert [round(final[("1", s)], 2) for s in "123"] == [0.57, 0.62, 0.60]
