"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/16-evaluating-during-training.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("will look 0.042 better than it is", "s08_pick", "0.0422   0.0162           42%"),
    ("0.18 better on a subject", "s06_domain", "earth                            3.180         3.362    0.182"),
    ("6\\,337 windows of 64", "s01_cost", "held-out set: 6337 windows of 64 tokens"),
    ("scoring all 6\\,337 held-out windows takes 5.99\\,s, 0.94\\,ms a window, against 28.9\\,ms", "s01_cost",
     "takes 5.99 s, 0.94 ms a window; an update takes 28.9 ms"),
    ("64 windows cost 2.1\\,\\% of the run, and the whole set 67.5\\,\\%", "s01_cost",
     "     64      4.0%      2.1%      0.8%      0.2%"),
    ("64 windows cost 2.1\\,\\% of the run, and the whole set 67.5\\,\\%", "s01_cost",
     "   6337     80.6%     67.5%     45.3%     17.2%"),
    ("follows $\\sigma/\\sqrt{n}$ with $\\sigma = 0.378$: 0.095 at 16 windows, 0.045 at 64, 0.023 at 256 and 0.011 at",
     "s02_noise", "one window's loss has a standard deviation of 0.378"),
    ("0.095 at 16 windows, 0.045 at 64, 0.023 at 256", "s02_noise", "     16                0.0951"),
    ("0.095 at 16 windows, 0.045 at 64, 0.023 at 256", "s02_noise", "     64                0.0453"),
    ("0.095 at 16 windows, 0.045 at 64, 0.023 at 256", "s02_noise", "    256                0.0230"),
    ("0.023 at 256 and 0.011 at 1\\,024", "s02_noise", "   1024                0.0107"),
    ("The law holds to within 0.002", "s02_noise", "     64                0.0453                  0.0470"),
    ("a 16-window evaluation reports a checkpoint 0.3 better or worse", "s02_noise", "0.0945         0.2951"),
    ("spreads by about 0.065, and its sign is wrong in 16\\,\\% to 46\\,\\% of draws", "s03_same",
     "-0.0656                  0.0638                     0.0127               16%     0%"),
    ("spreads by about 0.065, and its sign is wrong in 16\\,\\% to 46\\,\\% of draws", "s03_same",
     "-0.0126                  0.0652                     0.0064               46%     3%"),
    ("On the same 64 windows it spreads by 0.0064 to 0.0127, and its sign is wrong in at most 3\\,\\%", "s03_same",
     "0.0064               46%     3%"),
    ("the change of 0.013 between updates 1\\,900 and 2\\,000", "s03_same", " 1900 -> 2000      -0.0126"),
    ("the four rungs are 5.289, 3.641, 2.904 and 2.567", "s04_signals",
     "rungs: unigram 5.289, bigram 3.641, 3-gram 2.904, back-off 2.567"),
    ("falls from 3.991 at update 200 to 3.104 at 2\\,000", "s04_signals", "   200        3.991       4.010"),
    ("falls from 3.991 at update 200 to 3.104 at 2\\,000", "s04_signals", "  2000        3.104       3.127"),
    ("the unmatched brackets from 0.99 to 8.24 per thousand", "s04_signals", "0.834                    8.24"),
    ("the unmatched brackets from 0.99 to 8.24 per thousand", "s04_signals", "0.826                    0.99"),
    ("The signals cost 6.4\\,s a checkpoint, the full loss 4.5\\,s", "s04_signals",
     "seconds per checkpoint: all windows 4.5, the signals 6.4"),
    ("passes the bigram rung between updates 600 and 800", "s04_signals", "   600        3.770"),
    ("passes the bigram rung between updates 600 and 800", "s04_signals", "   800        3.609"),
    ("ranks them as the full loss does, +1.00; the unmatched brackets agree weakly, +0.50; repetition disagrees, "
     "$-0.32$; the share of distinct words does not move with the loss, $-0.02$", "s05_rank",
     "16 windows +1.00, repeated 4-grams -0.32, unmatched per 1k chars +0.50, distinct words -0.02"),
    ("the training loss falls from 3.599 to 1.548", "s07_past_best", "   100     3.599        4.713"),
    ("the training loss falls from 3.599 to 1.548", "s07_past_best", "  2000     1.548        5.326"),
    ("lowest at update 400, 4.552, and climbs to 5.326", "s07_past_best", "best checkpoint by full: update 400, all windows 4.552"),
    ("The 16 windows put the best at update 600", "s07_past_best", "best checkpoint by 16 windows: update 600, all windows 4.558"),
    ("Repetition in greedy text falls, from 0.796 to 0.262", "s07_past_best", "4.636             0.796"),
    ("Repetition in greedy text falls, from 0.796 to 0.262", "s07_past_best", "5.282             0.262"),
    ("training loss keeps falling, by 1.3, while its held-out loss climbs by 0.77", "s07_past_best",
     "   400     2.869        4.552"),
    ("which 2\\,000 updates read 34 times over", "s07_past_best", "update  training"),
    ("the loss on earth's held-out chapters is 0.182 higher; every other domain's is lower, by up to 0.051", "s06_domain",
     "quant                            2.971         2.920   -0.051"),
    ("Held out by chapter, earth science scores 3.180; held out as a domain, 3.362", "s06_domain", "3.180         3.362"),
    ("the five best lie within 0.056 of each other", "s08_pick", "spread of the five best: 0.0559"),
    ("With 16 windows, the picked checkpoint's measured loss is 0.042 below its true loss, it is the true best in 42\\,\\% "
     "of picks, and its true loss is 0.016 above the best", "s08_pick", "     16              4.5263                    4.5685      0.0422   0.0162           42%"),
    ("With 1\\,024 windows: 0.001, 84\\,\\% and 0.001", "s08_pick", "0.0011   0.0010           84%"),
    ("to 0.012 at 64, 0.005 at 256 and 0.001 at 1\\,024", "s08_pick", "     64              4.5443                    4.5562      0.0119"),
    ("to 0.012 at 64, 0.005 at 256 and 0.001 at 1\\,024", "s08_pick", "    256              4.5492                    4.5540      0.0048"),
    ("their last logged losses differ by 0.089", "s09_rng", "202745232301          3.737"),
    ("their last logged losses differ by 0.089", "s09_rng", "202745232301          3.826"),
    ("the cadence changes the fingerprint", "s09_rng", "training generator          100   466fdf9a8da4"),
    ("the cadence changes the fingerprint", "s09_rng", "training generator           50   b9d95e09bd1a"),
    ("both cadences end with fingerprint \\texttt{75bf3d89467a}", "s10_lab", "every 100: fingerprint 75bf3d89467a"),
    ("both cadences end with fingerprint \\texttt{75bf3d89467a}", "s10_lab", "every  50: fingerprint 75bf3d89467a"),
    ("the 64 logged windows give 3.1001 at update 2\\,000 against 3.1041 on all windows", "s10_lab",
     "logged held-out at 2000 3.1001, on all windows 3.1041"),
    ("evaluating took 1.6\\,\\% of the run every 100 updates and 2.8\\,\\% every 50", "s10_lab",
     "evaluating took 1.6% of the run"),
    ("evaluating took 1.6\\,\\% of the run every 100 updates and 2.8\\,\\% every 50", "s10_lab",
     "evaluating took 2.8% of the run"),
    ("scoring the whole held-out set took 5.99\\,s in one listing and 3.7\\,s in another", "s05_rank",
     "seconds per checkpoint: all windows 3.7"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_derived_numbers():
    assert round(28.9 / 16, 1) == 1.8 and round(0.94 / 1.8, 2) == 0.52 and round(0.378 / 0.005) ** 2 > 5_700 - 300
    assert round((0.378 / 0.005) ** 2, -2) == 5_700 and round(0.2951 / 0.0951) == 3
    assert round(0.0652 / 0.0064) == 10 and round(0.0638 / 0.0127) == 5
    assert round(4.010 - 3.991, 3) <= 0.08 and round(3.849 - 3.770, 3) == 0.079
    assert 2_000 * 16 * 64 == 2_048_000 and 0.5 < 2_048_000 / 3_710_719 < 0.6
    assert round(3.599 - 1.548, 1) == 2.1 and round(2.869 - 1.548, 1) == 1.3 and round(5.326 - 4.552, 2) == 0.77
    assert round(4.558 - 4.552, 3) == 0.006 and round(3.362 - 3.180, 2) == 0.18 and round(3.348 - 3.187, 2) == 0.16
    assert round(2_000 * 16 * 64 / 60_000) == 34 and round(3.826 - 3.737, 3) == 0.089
    assert round(3.1041 - 3.1001, 3) == 0.004 and round(0.378 / 64**0.5, 3) == 0.047
