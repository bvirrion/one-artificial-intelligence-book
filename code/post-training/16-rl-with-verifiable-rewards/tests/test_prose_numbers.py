"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output.
s04 prints laptop timings: its ratio is checked within a tolerance, not to the digit."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/post-training/16-rl-with-verifiable-rewards.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)
OUT = HERE / "outputs"
FIG = ROOT / "figdata/post-training/16-rl-with-verifiable-rewards"

CLAIMS = [
    ("it gets 0.713 of held-out sums right and works out 0.42 of them", "s02_seed",
     "sampled: score 0.713, worked share 0.42"),
    ("0.935 of its sampled sums are right and 0.99 of its replies are worked", "s04_loop",
     "after: greedy 0.995, sampled 0.935, worked share 0.99 sampled"),
    ("Greedy, the seed scores 0.882 and works out 0.52 of the sums", "s02_seed", "greedy : score 0.882, worked share 0.52"),
    ("Its sampled direct replies are right 0.552 of the time, its worked replies 0.929", "s02_seed",
     "direct replies: 230, right 0.552\n   sampled worked replies: 170, right 0.929"),
    ("Seven of the 16 sums teach nothing", "s03_one_step", "teach nothing: 7 of 16"),
    ("the 19 replies with a positive advantage gained 0.255", "s03_one_step", "advantage > 0: 19 replies, log-probability changed by +0.255"),
    ("the 17 with a negative one lost 1.318", "s03_one_step", "advantage < 0: 17 replies, log-probability changed by -1.318"),
    ("rises from 0.767 to 0.945 and their worked share from 0.52 to 0.98", "s04_loop",
     "updates   1- 10: reward 0.767, worked share 0.52, 15.6"),
    ("while replies grow from 15.6 to 26.0 ids", "s04_loop", "updates  91-100: reward 0.945, worked share 0.98, 26.0"),
    ("greedy from 0.882 to 0.995", "s04_loop", " seed: greedy 0.882, sampled 0.713"),
    ("The run stops in update~2, at reply 69: the policy wrote \\texttt{=611} for 572+179", "s05_crash",
     "stopped in update 2, reply 69: invalid literal for int() with base 10: '=611'"),
    ("from 0.32, 0.38 and 0.71 to 0.87, 0.95 and 0.97", "s06_lengths",
     "update 200: sampled 0.87 0.95 0.97, greedy 0.95 0.99 0.99, worked share 1.00 1.00 1.00"),
    ("from 0.47 to 0.62 to 0.83, 0.87 and 0.98", "s06_lengths",
     "update 200: sampled 0.83 0.87 0.98, greedy 0.90 0.96 0.99, worked share 0.73 1.00 1.00"),
    ("the share reaches 0.84 to 0.98 in twenty updates", "s07_because", "0.42 (0.55/0.93)   0.84 (0.70/0.91)"),
    ("0.84 to 0.99 in 200", "s07_because", "0.39 (0.74/0.92)   0.63 (0.85/0.93)   0.80 (0.99/0.98)   0.84 (0.97/0.97)"),
    ("worked replies are right 0.32 to 0.42 of the time against 0.50 to 0.77", "s07_because",
     "seed 1: 0.44 (0.50/0.32)   0.27 (0.61/0.57)   0.53 (0.76/0.90)   0.97 (0.91/0.97)"),
    ("stays at 0.15 on seed~2", "s07_because", "0.14 (0.86/0.84)   0.15 (0.87/0.87)"),
    ("from 0.42 to 0.94 by update 80 on seed~3", "s07_because", "0.44 (0.69/0.42)   0.19 (0.77/0.77)   0.22 (0.85/0.94)"),
    ("the worked replies of seed~2 going from 0.69 to 0.97", "s07_because", "0.54 (0.01/0.69)"),
    ("Replies average 13.8 ids at the seed, 26.0 at update 100 and 26.1 at 200", "s08_reply_lengths",
     "update   0: mean 13.8 ids;  685 replies at direct lengths,  514 at"),
    ("at update 200, 2 and 1\\,198", "s08_reply_lengths", "update 200: mean 26.1 ids;    2 replies at direct lengths, 1198"),
    ("from 22 to 30 ids at three digits, and a direct one 4 or 5", "s08_reply_lengths", "worked format: 22 to 30 ids"),
    ("1, 1 and 0 of 12\\,800 replies are right, the first at updates 73 and 11", "s10_from_nothing",
     "seed 1:  1 right replies of 12,800, in  1 updates (first: 73)"),
    ("13 to 25 replies are right", "s10_from_nothing", "seed 2: 25 right replies of 12,800"),
    ("from 1\\,000, 0.21 to 0.84", "s11_seed_strength", "1000 SFT updates: seed 0.10 0.21 0.45,  RL 100 0.62 0.77 0.82,  RL 200 0.59 0.84"),
    ("from 3\\,000, 0.89 to 0.99", "s11_seed_strength", "3000 SFT updates: seed 0.73 0.89 0.89"),
    ("scores 0.89 at the median against 0.93", "s11_seed_strength", "RL 100 0.83 0.93 0.94"),
    ("medians 0.86, 0.80 and 0.68", "s12_temperature", "T 1.3:       0.60 0.68 0.81"),
    ("medians 0.94, 0.95 and 0.96", "s12_temperature", "T 0.7:       0.77 0.86 0.93         0.76 0.88 0.90           0.83 0.94"),
    ("reward is 0.937 to 0.982 in their last twenty updates", "s09_loose", "seed 1: reward 0.982, updates 181-200"),
    ("peaks at 0.75 to 0.92 and ends at 0.57 to 0.81", "s09_loose", "0.38 -> 0.80 (update 50) -> 0.57"),
    ("\\texttt{4+6=10;0+6+1=7;5+7=12;1260} for 1270", "s09_loose", "504+766=4+6=10;0+6+1=7;5+7=12;1260     sum 1270"),
    ("The verifier's pick scores 0.50, 0.63, 0.64 and 0.57", "s13_verifier",
     "  16   0.36 0.36 0.71    0.56 0.57 0.84    0.59 0.78 0.89    0.94 0.97 0.99"),
    ("the vote 0.36, 0.52, 0.71 and 0.78", "s13_verifier", "   8   0.36 0.36 0.71    0.58 0.64 0.87    0.55 0.71 0.85"),
    ("on 0.74 of direct ones, of which 0.23 are right", "s13_verifier",
     "direct replies: verifier right on 0.73 0.74 0.99, share right 0.01 0.23 0.55"),
    ("The verifier is right on 0.69 of worked replies, of which 0.68 are right", "s13_verifier",
     "worked replies: verifier right on 0.69 0.69 0.94, share right 0.67 0.68 0.94"),
    ("its score falls to 0.000 to 0.007", "s13_verifier", "seed 1: reward 0.98, right 0.00 (updates 181-200); score 0.71->0.007"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, phrase
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), printed


def test_the_laptop_timing_ratio():
    text = (OUT / "s04_loop.txt").read_text(encoding="utf8")
    rl = float(re.search(r"replies: \d+ s, (\d+) ms each", text).group(1))
    sft = float(re.search(r"one SFT update of 32: (\d+) ms", text).group(1))
    assert 11 < rl / sft < 19 and "One RL update costs about fifteen supervised updates" in TEX


def _rows(name):
    with open(FIG / f"{name}.csv", encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data_matches_outputs():
    three = _rows("curves_3")
    assert len(three) == 21 and three[0]["score"] == "0.3775" and three[-1]["share"] == "0.9975"
    strength = {r["sft"]: r for r in _rows("strength")}
    assert strength["1000"]["after"] == "0.8425" and strength["3000"]["seed"] == "0.8875"
    lengths = {r["ids"]: r for r in _rows("lengths")}
    assert sum(int(r["update200"]) for r in lengths.values()) == 1200 and lengths["4"]["start"] == "286"
