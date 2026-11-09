"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/04-conversations-and-mid-training.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Sixty-one tokens, fifteen of them trained", "s01_render", "61 tokens, 15 of them trained"),
    ("Five kinds, 600 of each", "s02_dataset", "'plain': 600, 'capitals': 600, 'period': 600, 'brackets': 600, 'recall': 600"),
    ("A fifth of the tokens are trained", "s02_dataset", "trained tokens: 0.21 of all"),
    ("The longest conversation is 78 tokens", "s02_dataset", "tokens per conversation: 13 to 78"),
    ("fewer one-turn conversations than three-turn ones", "s02_dataset", "turns: {1: 793, 2: 1188, 3: 1019}"),
    ("it answers 26 tasks in 100 instead of 41", "s03_user_mask", "every token            0.542         0.97           0.26"),
    ("it answers 26 tasks in 100 instead of 41", "s03_user_mask", "replies only           0.386         0.98           0.41"),
    ("writes \\texttt{<|user|>} after its reply every time", "s03_user_mask", "0.26                  1.00"),
    ("The training loss, 0.542 against 0.386", "s03_user_mask", "0.542"),
    ("The mask of replies trains a fifth of the tokens, the other one nearly all of them", "s03_user_mask",
     "mask 'everything' trains 0.98 of the tokens"),
    ("0.99, then fades: 0.59, 0.14, 0.04, 0.00", "s05_fade", "rule followed           0.99  0.59  0.14  0.04  0.00"),
    ("Without a system prompt the model never follows a rule", "s05_fade",
     "rule unstated: follows  0.00  0.00  0.00  0.00  0.01"),
    ("The answers fall too, from 0.41 to 0.01", "s05_fade", "answer right            0.41  0.31  0.18  0.08  0.01"),
    ("without a system prompt as well, from 0.43 to 0.06", "s05_fade", "rule unstated: right    0.43  0.42  0.32  0.21  0.06"),
    ("Seven trained tokens instead of fifteen", "s06_ghost_data", "61 tokens, 7 of them trained"),
    ("0.98 on turns~1 to~2, 0.97 on turn~3, then 0.93 and 0.78", "s07_ghost",
     "ghost attention: rule followed          0.98  0.98  0.97  0.93  0.78"),
    ("0.35 against 0.41", "s07_ghost", "ghost attention: answer right           0.35"),
    ("keeps the rule 54 times in 100 at turn~2, against 98 when nobody asks", "s08_against",
     "ghost attention           0.99  0.54  0.95  0.93  0.74   |        0.98  0.95"),
    ("keeps the rule 99 times in 100 at turn~2", "s08_against", "ghost, 20% against        0.98  0.99"),
    ("the request takes it lower, 0.37 against 0.63", "s08_against",
     "rule in one-turn data     0.99  0.37  0.30  0.06  0.01   |        0.63"),
    ("The model's view now starts in the middle of a user message, and the system prompt is gone", "s09_cut_left",
     "system message kept: False"),
    ("Five-turn conversations are 73 to 113 tokens long", "s09_cut_left", "conversation: 89 tokens, 5 turns"),
    ("the view starts with the system prompt", "s10_keep_system", "<|begin|><|system|>Reply in capitals."),
    ("score 0.98 and 0.97, as high as the short conversation", "s11_policies",
     "rule                      0.98    0.44    0.33    0.98    0.97"),
    ("even uncut, it returns the word 17 times in 100", "s11_policies",
     "recall                    0.17    0.00    0.00    0.00    0.11"),
    ("every policy gives them 0.32 to 0.35", "s11_policies", "task                      0.35    0.32    0.35    0.35    0.35"),
    ("the held-out text loss has risen from 2.872 to 4.592", "s12_mid", "text loss: base 2.872, after mid-training 4.592"),
    ("Its score is 0.03, made of sums (0.14) and comparisons (0.04)", "s12_mid",
     "mid-trained          0.03   1.00      |    0.00    0.00    0.00    0.00    0.14    0.04"),
    ("0.13 against 0.08 on 30 examples, 0.36 against 0.31 on 300, 0.57 against 0.55", "s13_mid_sft",
     "after mid-training               0.04    0.13    0.36    0.57"),
    ("0.13 against 0.08 on 30 examples, 0.36 against 0.31 on 300, 0.57 against 0.55", "s13_mid_sft",
     "from the base model              0.00    0.08    0.31    0.55"),
    ("even its lowest seed is above the base model's median", "s13_mid_sft", "  lowest seed                    0.03    0.10    0.34"),
    ("stops on 0.88 of the replies instead of 1.00", "s14_space", "one space more                         0.88       0.09    0.34    0.49"),
    ("0.13, 0.34 and 0.57 with the right template", "s14_space", "same template                          1.00       0.13    0.34    0.57"),
    ("3.044 against 2.939", "s15_restart", "text 3.044   score after 300 examples 0.38"),
    ("3.044 against 2.939", "s15_restart", "text 2.939   score after 300 examples 0.35"),
    ("The training loss is lower at every point than with the anneal", "s15_restart", "restart at 2e-3   2.40 2.28 2.21 2.18 2.14"),
    ("the text loss after mid-training is 2.940, against 4.592 without", "s16_table",
     "mid-trained, half corpus      0.03       0.86      2.940"),
    ("raises the text loss to 6.476, 8.282 and 6.161", "s16_table", "base + 300 examples           0.31       1.00      6.476"),
    ("raises the text loss to 6.476, 8.282 and 6.161", "s16_table", "mid-trained + 300             0.36       1.00      8.282"),
    ("raises the text loss to 6.476, 8.282 and 6.161", "s16_table", "mid, half corpus + 300        0.34       1.00      6.161"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_differences():
    assert round(3.044 - 2.939, 3) == 0.105 and "0.105 higher" in TEX
    assert round(0.55 - 0.31, 2) == 0.24 and "gives 0.24 more" in TEX
    assert round(1_536_000 / 409_664, 1) == 3.7 and "3.7 fine-tuning runs" in TEX
    assert 1500 * 16 * 64 == 1_536_000 and "1\\,536\\,000 token positions" in TEX


def test_turn_lengths():
    from lab.chat import load_tokenizer
    from lab.conversations import RULES, make_conversations, render

    tok = load_tokenizer()
    lengths = []
    for kinds in (tuple(RULES), ("recall",), (None,)):
        convs = make_conversations(tok, 150, seed=4242, turns=5, kinds=kinds, fit=None, longer=64)
        lengths += [len(render(tok, c)[0]) for c in convs]
    assert (min(lengths), max(lengths)) == (73, 113)
