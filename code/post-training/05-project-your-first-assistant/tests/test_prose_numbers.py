"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/05-project-your-first-assistant.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The base model fails, at 0.12", "s01_acceptance", "suite score 0.12, needs 0.5"),
    ("The babbling replies pass, at 1.00", "s01_acceptance", "suite score 1.00, needs 0.5\n  acceptance PASS"),
    ("The base model fails four rows of six", "s02_test", "system kept, 8 turns, cut     1.00  needs >= 1.00  pass"),
    ("Twenty thousand conversations in all", "s03_data", "20000 conversations, fingerprint 998a29c8ba3d"),
    ("0.73 appear in the training data, word for word", "s03_data",
     "suite on seen words: 0.73 of its prompts are in the training data, echo 0.76 first_letter 0.72 last_word 0.00"),
    ("for the sums and comparisons all of them do", "s03_data", "add 1.00 compare 1.00"),
    ("On the held-out words, only the arithmetic prompts are", "s03_data",
     "suite on new words: 0.33 of its prompts are in the training data, echo 0.00 first_letter 0.00 last_word 0.00 "
     "plural 0.00 add 1.00"),
    ("The training conversations are at most 80 tokens long", "s03_data", "tokens: mean 31.2, longest 80"),
    ("The base model fails five", "s04_held_out", "suite, held-out words         0.00  needs >= 0.60  FAIL"),
    ("The loss falls from 1.43 to 0.32", "s05_run", "  600  1.432   0.28  1.00"),
    ("The loss falls from 1.43 to 0.32", "s05_run", " 3000  0.323   0.92  1.00"),
    ("The stop rate is 1.00 on every line printed", "s05_run", "  600  1.432   0.28  1.00"),
    ("The rule over eight turns holds 0.52 of the time", "s06_accept",
     "rule kept, 8 turns, cut       0.52  needs >= 0.80  FAIL"),
    ("Cut to 48 tokens, the same conversations keep the rule 0.98 of the time; to 80, 0.95; to 96, 0.91; to the "
     "full 116, 0.52", "s06_accept", "    80    71.8   3.65       0.95"),
    ("Cut to 48 tokens", "s06_accept", "    48    41.9   1.93       0.98"),
    ("to the full 116, 0.52", "s06_accept", "   116   107.2   5.65       0.52"),
    ("The model never read a prompt of 107 tokens", "s06_accept", "   116   107.2   5.65"),
    ("on held-out words 0.70 and 0.71", "s06_accept", "suite, held-out words         0.70"),
    ("on held-out words 0.70 and 0.71", "s07_six_turns", "suite, held-out words         0.71"),
    ("1.00 at 116 tokens", "s07_six_turns", "   116   107.2   5.65       1.00"),
    ("the suite on seen words is 0.86 in both runs", "s07_six_turns", "suite, exact match            0.86"),
    ("the suite falls to 0.65 and 0.55", "s08_no_mask", "suite, exact match            0.65"),
    ("the suite falls to 0.65 and 0.55", "s08_no_mask", "suite, held-out words         0.55"),
    ("writes the user's turn after every reply", "s08_no_mask", "writes <|user|> after reply   1.00"),
    ("the rule falls to 0.57", "s09_cut_left", "rule kept, 8 turns, cut       0.57"),
    ("the system prompt is gone from every cut prompt", "s09_cut_left", "system kept, 8 turns, cut     0.00"),
    ("53 keys missing and 53 unexpected", "s10_silent_load", "53 keys missing, 53 unexpected"),
    ("The test fails five rows of seven", "s10_silent_load", "stops by itself               0.00  needs >= 0.95  FAIL"),
    ("its lower end is 0.02 above the bar", "s11_intervals", "suite, exact match            0.86 [0.82,0.90]"),
    ("from 0.65 to 0.75", "s11_intervals", "suite, held-out words         0.71 [0.65,0.75]"),
    ("0.44 on seen words and 0.45 on held-out ones", "s11_intervals", "0.44 [0.39,0.50]   n=300"),
    ("0.44 on seen words and 0.45 on held-out ones", "s11_intervals", "0.45 [0.39,0.50]   n=300"),
    ("where it holds 0.92 of the time, and over eight turns cut to its window 0.91", "s11_intervals",
     "rule kept at turn 3           0.99 [0.98,1.00]  0.92 [0.89,0.95]"),
    ("over eight turns cut to its window 0.91", "s11_intervals", "0.91 [0.86,0.95]   n=150"),
    ("its late rule is checked at turn~2", "s11_intervals", "small: the late rule is checked at turn 2"),
    ("The adapter trains about a tenth as many parameters, 83\\,968", "s12_lora", "lora  trainable  83,968  lr 0.003"),
    ("its training loss ends at 0.860 against 0.321", "s12_lora", "final loss 0.860"),
    ("its training loss ends at 0.860 against 0.321", "s12_lora", "final loss 0.321"),
    ("0.49 on seen words and 0.44 on held-out ones, against 0.86 and 0.71", "s12_lora",
     "suite, exact match            0.86  0.49"),
    ("0.49 on seen words and 0.44 on held-out ones, against 0.86 and 0.71", "s12_lora",
     "suite, held-out words         0.71  0.44"),
    ("Thirteen of the 25 words in them occur in the corpus", "s13_off_suite", "words found in the corpus 13/25"),
    ("Every reply stops", "s13_off_suite", "stopped 1.00"),
    ("gets \\texttt{after}", "s13_off_suite", "'What day comes after Monday?'               -> 'after'"),
    ("gets \\texttt{feather}", "s13_off_suite", "-> 'feather'"),
    ("gets \\texttt{g}, the first letter", "s13_off_suite", "'Last letter of garden'                      -> 'g'"),
    ("gets \\texttt{mouses}", "s13_off_suite", "-> 'mouses'"),
    ("such as \\texttt{morems} or \\texttt{hairwise}", "s13_off_suite", "-> 'hairwise'"),
    ("such as \\texttt{morems}", "s13_off_suite", "-> 'morems'"),
    ("The second answer is wrong: 4+5 is not 10", "s14_package", "'[10]'"),
    ("The rule is kept on both turns", "s14_package", "'[rivers]'"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_differences():
    assert round(0.86 - 0.71, 2) == 0.15 and "the base model loses 0.15 when the words change" in TEX
    assert 25 - 13 == 12 and "twelve of the 25 words in the replies are not words the corpus contains" in TEX
    assert 528 * 128 == 67_584 and "67\\,584 of them are the head" in TEX
    assert round(942_848 / 83_968) == 11 and "about a tenth as many parameters" in TEX
    assert round(0.82 - 0.80, 2) == 0.02
