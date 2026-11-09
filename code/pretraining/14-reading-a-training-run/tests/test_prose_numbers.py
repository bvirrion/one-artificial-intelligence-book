"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/14-reading-a-training-run.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("the held-out loss falls from 3.976 at update 250 to 3.144 at the end", "s01_jsonl", "250: 3.976"),
    ("the held-out loss falls from 3.976 at update 250 to 3.144 at the end", "s01_jsonl", "2000: 3.144"),
    ("The log costs 140 kilobytes for 2\\,000 updates", "s01_jsonl", "2000 lines, 139,563 bytes"),
    ("PyTorch cannot find 2\\,162\\,688 bytes", "s02_tensor", "you tried to allocate 2162688 bytes"),
    ("gives back 786\\,MiB of the 1\\,135 held at 400 updates", "s02_tensor", "after malloc_trim 1135 -> 349 MiB"),
    ("a frozen model scored on fresh batches spreads by 0.088, the run's own losses by 0.093", "s03_noise",
     "mean 3.1079, sd 0.0930"),
    ("a frozen model scored on fresh batches spreads by 0.088, the run's own losses by 0.093", "s03_noise",
     "mean 3.0895, sd 0.0877"),
    ("$\\mathrm{sd}(\\text{window})/\\sqrt{16} = 0.099$", "s03_noise", "sqrt(16):  0.0989"),
    ("which would be 0.059", "s03_noise", "sqrt(1024): 0.0585"),
    ("The run ends 0.021 above the clean one", "s04_smooth", "clean 3.1436, spiked 3.1650"),
    ("The raw loss jumps by 2.39 and stays 0.1 above the clean run for 104 updates", "s04_smooth",
     "raw                                2.393             1202                104"),
    ("shows a bump of 0.25, 48 updates late", "s04_smooth", "EMA 0.99                           0.252             1250"),
    ("with 0.999, 0.057, never 0.1 above", "s04_smooth", "EMA 0.999                          0.057             1363                  0"),
    ("The norm is 27 at update 31", "s05_norms", "largest norm before clip: 27.02 at update 31"),
    ("only 4\\,\\% of warmup", "s05_norms", "warmup 1-100          0.598        0.04"),
    ("and rises again, to 0.77", "s05_norms", "1501-2000             0.770"),
    ("It then falls below 0.5", "s05_norms", "101-500               0.441"),
    ("its output's standard deviation is 4.65 at update 500, against 0.07 for the first attention", "s06_activations",
     "attention0              0.03      0.07      0.18      0.21"),
    ("its output's standard deviation is 4.65 at update 500, against 0.07 for the first attention", "s06_activations",
     "feed_forward0           1.04      4.65      3.89      2.47"),
    ("the stream after the first block, at 4.74", "s06_activations", "block0                  1.08      4.74"),
    ("falls back to 2.6", "s06_activations", "block1                  1.13      4.85      4.07      2.65"),
    ("Biology is the hard one, at 3.45 at the end against 2.94 for quantitative finance", "s07_domains",
     "3.498   3.451"),
    ("Biology is the hard one, at 3.45 at the end against 2.94 for quantitative finance", "s07_domains",
     "2.966   2.939"),
    ("falls least, 0.77", "s07_domains", "3.451   0.767"),
    ("The mix explains 0.058 of the variance", "s08_batch_mix", "by the trend 0.607, by trend and batch mix 0.665"),
    ("A batch of biology costs 0.43 more than one of maths", "s08_batch_mix", "biology +0.43"),
    ("the run ends at 3.1480, against 3.144 without faults", "s10_skip", "held-out loss at 2000: 3.1480; skipped updates by the end: 40"),
    ("Every logged loss is finite", "s10_skip", "every logged loss finite: True"),
    ("their held-out losses end 0.026 apart", "s11_seeds", "3.099 - 3.134    0.782 - 0.812    1.767 - 1.907    3.137 - 3.163"),
    ("the only one that does half of its falling after update 1\\,000", "s07_domains", "0.767        0.51"),
    ("then nearly double for the rest of the run", "s11_seeds", "0.404 - 0.428"),
    ("then nearly double for the rest of the run", "s11_seeds", "0.782 - 0.812"),
    ("the five seeds' largest jumps lie between 1.27 and 1.44", "s11_seeds", "by seed: 1.27, 1.44, 1.27, 1.42, 1.28"),
    ("stays between 1.7 and 2.3 times the rate", "s11_seeds", "1.994 - 2.279"),
    ("stays between 1.7 and 2.3 times the rate", "s11_seeds", "1.689 - 1.856"),
    ("an update takes 34.0 ms, of which fetching its batch takes 0.20 ms and the logging work 1.63 ms, 4.8\\,\\%",
     "s09_time", "an update, median: 34.0 ms, of which fetching the batch 0.20 ms and logging 1.63 ms (4.8%)"),
    ("the hooks add 1.9 ms", "s09_time", "an update with the hooks on: 35.9 ms"),
    ("An evaluation every 250 updates adds 8.0\\,\\%", "s09_time", "every 250 updates, 8.0% of the updates' time"),
    ("its largest jump is 4.83, and it ends at 3.6398, worse than G3's 3.1436", "s12_scale",
     "G5    934,656          5.31  0.340 0.422   4.83          1.58  2.36               29.35 18.86   0.0778    3.6398"),
    ("its largest jump is 4.83, and it ends at 3.6398, worse than G3's 3.1436", "s12_scale",
     "G3    171,264         27.02  0.598 0.788   1.27          1.74  1.76                4.96  2.65   0.0930    3.1436"),
    ("stays between 1.58 and 2.36 times the rate", "s12_scale", "1.86  1.66"),
    ("its last block's outputs reach a standard deviation of 29 where G3's reach 5", "s12_scale", "29.35 18.86"),
    ("the spiked one leaves it by 1.86 widths, 22 updates after the spike, and stays out for 352 updates", "s13_lab",
     "seed 6, spiked     smoothed loss            1.86 at  623                352"),
    ("A healthy sixth seed stays within one width of the band of five at every update after warmup", "s13_lab",
     "seed 6             smoothed loss            0.95 at  461                  0"),
    ("leaves the norm band by 8.54 widths at update 312", "s13_lab", "seed 6             norm                     8.54 at  312                 46"),
    ("the ratio band by 4.08 at update 545", "s13_lab", "seed 6             ratio / lr               4.08 at  545                114"),
    ("117 against 46 and 148 against 114", "s13_lab", "8.54 at  312                117"),
    ("117 against 46 and 148 against 114", "s13_lab", "4.08 at  545                148"),
]


@pytest.mark.parametrize(("phrase", "step", "printed"), CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), (step, printed)


def test_derived_numbers():
    assert round(139_563 / 2000) == 70 and round(1135 - 349) == 786 and 1024 * 528 * 4 == 2_162_688
    assert round(0.0989 * 4, 4) == 0.3956 and round(0.3956 / 8, 3) == 0.049 and round((2 * 0.093 / 0.01) ** 2) == 346
    assert round(0.665 - 0.607, 3) == 0.058 and round(0.058 / (1 - 0.607), 2) == 0.15
    assert round(3.163 - 3.137, 3) == 0.026 and round(3.1650 - 3.1436, 3) == 0.021 and round(3.1480 - 3.144, 3) == 0.004
    assert 623 - 601 == 22 and round(29.35 / 4.96) == 6 and round(3.6398 - 3.1436, 1) == 0.5
    assert round(0.340 / 0.598, 1) == 0.6 and round(0.422 / 0.788, 1) == 0.5 and 934_656 / 110_016 < 9
    assert round(0.782 / 0.404, 1) == 1.9 and round(35.9 - 34.0, 1) == 1.9 and round(0.20 / 34.0 * 100, 1) == 0.6
    assert round(1250 - 1202) == 48 and round(0.0006 * 99, 3) == 0.059 and round(3.592 - 3.525, 3) == 0.067
