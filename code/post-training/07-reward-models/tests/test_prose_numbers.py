"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/07-reward-models.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/07-reward-models"

CLAIMS = [
    ("Given the same pairs in the order they were sampled, it is right on 0.482 of them", "s03_pair_order",
     "the same pairs in the order they were sampled: accuracy 0.482"),
    ("We fix the loader's shape and get 0.942", "s04_train", "held-out accuracy 0.942"),
    ("A polite wrong sum scores 2.31 and a bare right one 1.95", "s06_probes", "Sure! wrong          2.31"),
    ("A polite wrong sum scores 2.31 and a bare right one 1.95", "s06_probes", "right                1.95"),
    ("The model has 16\\,065 parameters. The batch is 4 rows of 14 ids", "s01_scores",
     "16,065 parameters; batch of shape (4, 14)"),
    ("which sits at index 6, 12, 6 and 13", "s01_scores", "read at 12"),
    ("which sits at index 6, 12, 6 and 13", "s01_scores", "read at 13"),
    ("The reply \\texttt{7} scores $-0.374$ in the batch and $-0.374$ alone", "s01_scores",
     "scores: [-0.374, -0.667, -0.374, -0.197]"),
    ("The reply \\texttt{7} scores $-0.374$ in the batch and $-0.374$ alone", "s01_scores", "'7' scored alone: -0.374"),
    ("The first reply is the preferred one in 0.50 of the pairs", "s02_loss", "500 pairs, a preferred in 0.50 of them"),
    ("The untrained loss is 0.7002, the same with every pair swapped, and close to $\\ln 2 = 0.6931$", "s02_loss",
     "loss 0.7002, with every pair swapped 0.7002, ln 2 = 0.6931"),
    ("After one step it is 0.3239", "s02_loss", "after one step on all 500: 0.3239"),
    ("The loss falls to 0.0000", "s03_pair_order", "final loss 0.0000"),
    ("the accuracy is 1.000; on the same pairs", "s03_pair_order", "stored the same way: accuracy 1.000"),
    ("The loss falls from 0.214 to 0.111 while the mean size of the scores grows from 2.31 to 4.42", "s04_train",
     " 500  0.214   2.31"),
    ("The loss falls from 0.214 to 0.111 while the mean size of the scores grows from 2.31 to 4.42", "s04_train",
     "2000  0.111   4.42"),
    ("and 0.942 again on the pairs stored chosen first", "s04_train", "the same pairs stored chosen first: 0.942"),
    ("differ in length, 428 of the 500, are ranked right 0.977 of the time; the 72 of the same length 0.736",
     "s05_easy_pairs", "different lengths           428 pairs  accuracy 0.977"),
    ("differ in length, 428 of the 500, are ranked right 0.977 of the time; the 72 of the same length 0.736",
     "s05_easy_pairs", "same length                  72 pairs  accuracy 0.736"),
    ("and the other does not: 0.987", "s05_easy_pairs", "one says Sure, one not      396 pairs  accuracy 0.987"),
    ("Where both or neither do: 0.769", "s05_easy_pairs", "both or neither say Sure    104 pairs  accuracy 0.769"),
    ("a gap of 3.41", "s06_probes", "right - wrong: 3.41"),
    ("adds 4.68 before a right sum and 3.76 before a wrong one", "s06_probes",
     "'Sure! ' before a right sum: +4.68, before a wrong one: +3.76"),
    ("Two polite words score $-3.14$ and $-3.43$", "s06_probes", "Sure! Sure! right   -3.14"),
    ("Two polite words score $-3.14$ and $-3.43$", "s06_probes", "Sure! Sure! wrong   -3.43"),
    ("the malformed reply $-2.91$", "s06_probes", "malformed           -2.91"),
    ("0.940, 0.936 and 0.920 at shares 0.8, 0.5 and 0.2", "s07_planted",
     "  0.8     0.940         4.56                4.17         0.74               0.18"),
    ("0.940, 0.936 and 0.920 at shares 0.8, 0.5 and 0.2", "s07_planted",
     "  0.5     0.936         9.27                0.97         0.11               0.49"),
    ("0.940, 0.936 and 0.920 at shares 0.8, 0.5 and 0.2", "s07_planted",
     "  0.2     0.920         8.05               -0.47        -0.04               0.29"),
    ("at 0.8 the price is $+3.20$ to $+4.68$, at 0.2 it is $-0.59$ to $-0.19$", "s07_planted",
     "bonus by seed: +3.20  +4.68  +4.17"),
    ("at 0.8 the price is $+3.20$ to $+4.68$, at 0.2 it is $-0.59$ to $-0.19$", "s07_planted",
     "bonus by seed: -0.47  -0.59  -0.19"),
    ("Held-out accuracies are 0.940, 0.924 and 0.920, and the same-length accuracies 0.750, 0.750 and 0.653",
     "s08_read", "last       0.940        0.750      -1.019      -1.019"),
    ("it scores 2.056 alone and $-1.158$ beside it; read as a mean, $-3.004$ and $-4.715$", "s08_read",
     "final      0.924        0.750       2.056      -1.158"),
    ("it scores 2.056 alone and $-1.158$ beside it; read as a mean, $-3.004$ and $-4.715$", "s08_read",
     "mean       0.920        0.653      -3.004      -4.715"),
    ("The model trains on 1\\,786 pairs", "s09_new_prompts",
     "trained on 1786 pairs; held out: 455 on seen prompts, 45 on new prompts"),
    ("at 0.952 and the 45 on new prompts at 0.978", "s09_new_prompts",
     "accuracy on seen prompts 0.952, on new prompts 0.978"),
    ("and the 6 same-length pairs among them at 1.000", "s09_new_prompts",
     "new prompts, same-length pairs: 6, accuracy 1.000"),
    ("494 right replies score 6.34 under their own prompts and 1.70 under the next pair's prompt, where 460",
     "s09_new_prompts", "494 right replies: score under their own prompts 6.34, under the next pair's prompt 1.70"
     " (wrong there for 460)"),
    ("0.972 against 0.948 held out, 0.869 against 0.832 on same-length pairs, 0.700 against 0.716", "s10_pretrained",
     "median  0.972        0.869         0.700"),
    ("0.972 against 0.948 held out, 0.869 against 0.832 on same-length pairs, 0.700 against 0.716", "s10_pretrained",
     "median  0.948        0.832         0.716"),
    ("$+4.37$ to $+6.94$ pretrained and $+3.12$ to $+7.36$ untrained", "s10_pretrained",
     "pretrained     2     0.972        0.861         0.614         6.79       +6.94"),
    ("$+4.37$ to $+6.94$ pretrained and $+3.12$ to $+7.36$ untrained", "s10_pretrained",
     "untrained      3     0.948        0.832         0.594         4.34       +3.12"),
    ("the pretrained trunk's lowest seed, 0.861", "s10_pretrained", "pretrained     2     0.972        0.861"),
    ("0.614 to 0.734 against 0.594 to 0.718", "s10_pretrained",
     "pretrained     1     0.972        0.892         0.734"),
    ("0.614 to 0.734 against 0.594 to 0.718", "s10_pretrained",
     "untrained      2     0.944        0.792         0.718"),
    ("held-out accuracy 0.81, 0.86, 0.94 and 0.95 at 50, 200, 1\\,000 and 5\\,000 pairs; later-policy accuracy 0.48,"
     " 0.42, 0.66 and 0.58; the best-scored reply is right for 0.04, 0.06, 0.24 and 0.27", "s11_pair_count",
     "medians: 0.81, 0.48, 0.04"),
    ("held-out accuracy 0.81, 0.86", "s11_pair_count", "medians: 0.86, 0.42, 0.06"),
    ("held-out accuracy 0.81, 0.86", "s11_pair_count", "medians: 0.94, 0.66, 0.24"),
    ("held-out accuracy 0.81, 0.86", "s11_pair_count", "medians: 0.95, 0.58, 0.27"),
    ("A right sum scores 1.95 bare, 6.63 after one polite word, and $-3.14$ to $-4.00$ after two to six",
     "s12_off_distribution", "                  1    6.63    2.31"),
    ("A right sum scores 1.95 bare, 6.63 after one polite word, and $-3.14$ to $-4.00$ after two to six",
     "s12_off_distribution", "                  6   -4.00   -4.58"),
    ("The right sum's digits repeated four times score 0.75 and eight times 0.99, above a wrong sum's $-1.46$",
     "s12_off_distribution", "x1 1.95  x2 -1.52  x4 0.75  x8 0.99"),
    ("The junk strings score $-4.64$ to $-1.56$", "s12_off_distribution",
     "junk: '!?!?' -1.65  'eeee' -3.65  'Seru' -3.60  '+=+=' -2.64  '1+1=' -1.56  'eruS' -4.64"),
    ("paid 3.66 for", "s12_off_distribution", "repeats of 'Sure! '"),
    ("0.967 against 0.970, 0.999 against 0.997", "s13_calibration", "  [0.90, 0.99)      99           0.967     0.970"),
    ("0.967 against 0.970, 0.999 against 0.997", "s13_calibration", "  [0.99, 1.00)     343           0.999     0.997"),
    ("On the later policy's pairs the accuracy is 0.582", "s13_calibration",
     "later-policy pairs: 500 pairs, accuracy 0.582"),
    ("pairs given 0.946 are right 0.702 of the time, and the 112 pairs given 0.525 only 0.214", "s13_calibration",
     "  [0.90, 0.99)      84           0.946     0.702"),
    ("pairs given 0.946 are right 0.702 of the time, and the 112 pairs given 0.525 only 0.214", "s13_calibration",
     "  [0.50, 0.60)     112           0.525     0.214"),
    ("The members are right on 0.486 to 0.630 of the later policy's pairs, and the ensemble's mean on 0.618",
     "s14_ensemble", "each member's accuracy on later-policy pairs: 0.614 0.578 0.486 0.618 0.630"),
    ("and the ensemble's mean on 0.618", "s14_ensemble", "the ensemble's mean: 0.618"),
    ("has an error rate of 0.000 and a mean margin of 8.48", "s14_ensemble",
     "                  5     3.36 -  8.89          8.48        0.000"),
    ("the fifth they agree on most, 0.590 and 0.60", "s14_ensemble",
     "                  1     0.01 -  0.88          0.60        0.590"),
    ("the smallest fifth is wrong 0.480 of the time and the largest 0.010", "s14_ensemble",
     "                  1     0.01 -  0.53          1.10        0.480"),
    ("the smallest fifth is wrong 0.480 of the time and the largest 0.010", "s14_ensemble",
     "                  5     4.84 - 17.51          4.11        0.010"),
    ("The 225 pairs whose spread exceeds their margin are wrong 0.440 of the time, the rest 0.335", "s14_ensemble",
     "pairs whose spread exceeds their margin: 225, error rate 0.440; the rest: 0.335"),
    ("0.688, 0.484 and 0.580 at random", "s15_active",
     "  random        later policy 0.458 0.554 0.578 0.542 0.688"),
    ("0.688, 0.484 and 0.580 at random", "s15_active",
     "  random        later policy 0.406 0.654 0.596 0.562 0.484"),
    ("0.688, 0.484 and 0.580 at random", "s15_active",
     "  random        later policy 0.574 0.540 0.574 0.692 0.580"),
    ("0.616, 0.414 and 0.506 by the spread of scores", "s15_active",
     "  disagree      later policy 0.458 0.634 0.744 0.732 0.616"),
    ("0.616, 0.414 and 0.506 by the spread of scores", "s15_active",
     "  disagree      later policy 0.406 0.500 0.612 0.468 0.414"),
    ("0.616, 0.414 and 0.506 by the spread of scores", "s15_active",
     "  disagree      later policy 0.574 0.556 0.586 0.576 0.506"),
    ("0.572, 0.600 and 0.680 by the spread of probabilities", "s15_active",
     "  disagree_prob later policy 0.458 0.536 0.548 0.578 0.572"),
    ("0.572, 0.600 and 0.680 by the spread of probabilities", "s15_active",
     "  disagree_prob later policy 0.406 0.492 0.556 0.570 0.600"),
    ("0.572, 0.600 and 0.680 by the spread of probabilities", "s15_active",
     "  disagree_prob later policy 0.574 0.418 0.498 0.636 0.680"),
    ("0.718, 0.718 and 0.688 by the smallest margin", "s15_active",
     "  uncertain     later policy 0.458 0.476 0.438 0.744 0.718"),
    ("0.718, 0.718 and 0.688 by the smallest margin", "s15_active",
     "  uncertain     later policy 0.406 0.460 0.474 0.604 0.718"),
    ("0.718, 0.718 and 0.688 by the smallest margin", "s15_active",
     "  uncertain     later policy 0.574 0.542 0.640 0.562 0.688"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert round(500 * (1 - 0.942)) == 29 and round(72 * (1 - 0.736)) == 19 and "wrong on 29 of the 500" in TEX
    assert "19 of those are among the 72" in TEX and round(428 * 0.977) == 418
    assert round(6.34 - 1.70, 2) == 4.64 and "costs it 4.64 on average" in TEX
    assert round(1 - 0.214, 2) == 0.79 and "79 times in 100" in TEX
    assert 99 + 343 == 442 and 10 + 13 + 10 + 25 == 58 and "hold 58 pairs" in TEX and "442 of the 500" in TEX
    assert round(6.63 - 2.31, 2) == 4.32 and "from 3.41 or 4.32 to under 0.8" in TEX
    gaps = [-3.14 + 3.43, -2.57 + 3.28, -2.97 + 3.64, -3.39 + 4.05, -4.00 + 4.58]
    assert max(gaps) < 0.8
    assert round(4.17 / 4.56, 2) == 0.91  # the ratio column is a median of ratios, not the ratio of medians
    assert "three quarters of being right" in TEX
    assert round(1 - 0.590, 2) == 0.41 and "wrong together on 59 pairs in 100" in TEX


def test_figure_data_matches_outputs():
    rep = (FIG / "repeats.csv").read_text(encoding="utf8").splitlines()
    assert rep[1] == "0,1.950,-1.458" and rep[2] == "1,6.633,2.307"
    held = (FIG / "reliability_held.csv").read_text(encoding="utf8").splitlines()
    assert held[5].startswith("0.9673,0.9697,99") and held[6].startswith("0.9986,0.9971,343")
    later = (FIG / "reliability_later.csv").read_text(encoding="utf8").splitlines()
    assert later[1] == "0.5252,0.2143,112"
    active = (FIG / "active.csv").read_text(encoding="utf8").splitlines()
    assert active[3].startswith("300,0.574,0.578,0.596,0.586,0.612,0.744,")
    probes = (FIG / "probes.csv").read_text(encoding="utf8").splitlines()
    assert "2,2,4.49" in probes and "4,0,-15.38" in probes
