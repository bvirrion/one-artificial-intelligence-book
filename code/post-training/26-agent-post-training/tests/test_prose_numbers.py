"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/26-agent-post-training.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/26-agent-post-training"

CLAIMS = [
    ("it learns to call the calculator for every three-digit sum and gets 0.95 of them right", "s04_sft",
     "sum             200   0.95    1.00"),
    ("on 200 sums of 200 it writes the result itself, \\texttt{1127} for $964+161$", "s05_unmasked",
     "results written by the model 200, answers right 0.00; e.g. tool_call 'calc 964 + 161' | tool_result '1127'"),
    ("A three-digit sum is four messages and a small sum two.", "s02_env", "  tool_result  '1458'"),
    ("A third of the episodes are three-digit sums with a call, four messages each.", "s03_record", "sum 4: 666"),
    ("One changed byte and the file no longer reads.", "s03_record", "the episodes do not match the fingerprint"),
    ("Every three-digit sum gets a call and 0.95 are right; no other task gets one.", "s04_sft",
     "small           200   0.58    0.00"),
    ("The small sums, answered directly, are right 0.58 of the time", "s04_sft", "small           200   0.58    0.00"),
    ("0.184 against 0.058 at the end of training", "s05_unmasked", "final training loss                   0.058    0.184"),
    ("it is 0.387 against 0.345", "s05_unmasked", "held-out loss, the model tokens       0.345    0.387"),
    ("0.97 of the sums right against 0.95", "s05_unmasked", "sum right                              0.95     0.97"),
    ("0.73 of the small sums against 0.58", "s05_unmasked", "small right                            0.58     0.73"),
    ("answers \\texttt{21110110100}", "s05_unmasked", "assistant '21110110100'"),
    ("42 wrong results; the masked run copies 34 into its answer, the unmasked one 38", "s07_faulty",
     "masked    wrong results 42: copied into the answer 34, answered right anyway 0"),
    ("42 wrong results; the masked run copies 34 into its answer, the unmasked one 38", "s07_faulty",
     "unmasked  wrong results 42: copied into the answer 38"),
    ("lifts the small sums from 0.58 to 0.99 and costs 0.67 calls per task instead of 0.33", "s06_when",
     "small              0.00 / 0.58      1.00 / 0.99"),
    ("lifts the small sums from 0.58 to 0.99 and costs 0.67 calls per task instead of 0.33", "s06_when",
     "calls per task: rule 0.33, always 0.67"),
    ("at 0.40 calls per task, the rule passes and the call-everything run fails", "s06_when",
     "a budget of 0.40 calls per task: rule pass, always FAIL"),
    ("its loss on a small sum's answer is 5.24 nats against 1.39 with no call, and it keeps one call in a hundred",
     "s06_when", "small 0.01 1.39 5.24"),
    ("0.00 nats with one", "s06_when", "judge reader: kept, loss without the call, with it: small 0.92 7.14 0.00"),
    ("7.14 nats without, so it keeps 0.92 of the small sums' calls", "s06_when",
     "small 0.92 7.14 0.00"),
    ("The codes of words seen in training are right 0.96 of the time, those of new words never", "s10_two_tools",
     "code, seen words      200   0.96  0.00    1.00"),
    ("the model calls \\texttt{lookup clattern} and the table has no such entry", "s10_two_tools",
     "tool_call 'lookup clattern' | tool_result 'error: no such entry'"),
    ("the word tasks' echo family fails for the same reason, at 0.14", "s10_two_tools",
     "echo                   51   0.14  0.00    0.00"),
    ("At 0.6 and 0.8 the call is gone within the first third of training, and the greedy rate is 0.00", "s09_rl",
     "0.6               0.56   0.02     0.00     0.73"),
    ("At 0.4, just under 0.49, the greedy rate is 0.80, and the sampled rate is still falling at the end, from 0.77 "
     "to 0.69", "s09_rl", "0.4               0.77   0.69     0.80     0.67"),
    ("direct accuracy rises from 0.51 to 0.67 at price 0.4 and to 0.73 at 0.6", "s09_rl",
     "0.6               0.56   0.02     0.00     0.73"),
    ("RL stops calling on three-digit sums: called 0.00 and right 0.00 after training", "s09_rl",
     "cut at 12 ids     0.86   1.00     1.00     0.49          0.00   0.00"),
    ("the longest is 87 ids, past SMALL's window of 64", "s11_screen", "longest episode 87 ids"),
    ("With the training names, every form is sent right.", "s11_screen",
     "training names  forms sent right 1.00; name 1.00, age 1.00, button 1.00"),
    ("The age goes into the right cell and the right button is clicked 0.99 of the time", "s11_screen",
     "new names       forms sent right 0.00; name 0.00, age 0.99, button 0.99"),
    ("What it types in the name field is a training name, \\texttt{Bo} for \\texttt{Jo}", "s11_screen",
     "'Name Jo, age 7. a1 Name [] b1 Send b2 Age []'"),
    ("What it types in the name field is a training name, \\texttt{Bo} for \\texttt{Jo}", "s11_screen",
     "assistant 'type a1 Bo'"),
    ("Without them the model answers \\texttt{nooner} to a sum after the error, and none is right.", "s08_recover",
     "no error states                    0.00   1.00        0.96"),
    ("Without them the model answers \\texttt{nooner} to a sum after the error, and none is right.", "s08_recover",
     "assistant 'nooner'"),
    ("it calls again with the spaces, 0.94 of the sums are right, and the clean sums lose nothing", "s08_recover",
     "recorded errors                    0.94   2.00        0.99"),
    ("The 41 episodes it adds are its own mistakes, a wrong digit such as \\texttt{calc 700 + 633} for $700+632$",
     "s08_recover", "tool_call (context) 'calc 700 + 633'"),
    ("Its clean sums fell from 0.96 to 0.80", "s08_recover", "DAgger                             0.00   1.00        0.80              41"),
]


@pytest.mark.parametrize("phrase,output,needle", CLAIMS)
def test_claim(phrase, output, needle):
    assert phrase in TEX, phrase
    assert needle in (OUT / f"{output}.txt").read_text(encoding="utf8"), needle


def test_figure_data():
    mask = (FIG / "mask.csv").read_text(encoding="utf8")
    assert "3;end missed;0.0000;0.0000;0.0000;1.0000" in mask
    rl = (FIG / "rl.csv").read_text(encoding="utf8").splitlines()
    assert rl[3] == "0.4;0.7667;0.6881;0.7950;0.6700;1.0000" and rl[4].startswith("0.6;0.5643;0.0243;0.0000")
    assert (FIG / "rl_threshold.csv").read_text(encoding="utf8").splitlines()[1] == "0.4950;0"
    traj = (FIG / "trajectory.csv").read_text(encoding="utf8").splitlines()[1:]
    assert len(traj) == 43 and sum(r.split(";")[4] == "trained" for r in traj) == 21
    assert sum(r.endswith(";1") for r in traj) == 27
