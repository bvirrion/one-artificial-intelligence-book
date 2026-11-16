"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                      (ROOT / "parts/generative-media/05-measuring-video-models.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("scores 0.12 on our per-frame Fr\\'echet distance", "s02_frozen_clip", "frozen: per-frame distance   0.12"),
    ("whose squares move, scores 2.73", "s02_frozen_clip", "video: per-frame distance   2.73"),
    ("to a squared error of 0.0004", "s01_frame_distance", "squared error 0.0004"),
    ("Two sets of real clips are 0.02 apart", "s01_frame_distance", "real: per-frame distance   0.02"),
    ("The frozen clip scores 0.12 and the frame model 0.28; the two video models, 2.73 and 1.98",
     "s02_frozen_clip", "per-frame: per-frame distance   0.28"),
    ("The frozen clip scores 0.12 and the frame model 0.28; the two video models, 2.73 and 1.98",
     "s02_frozen_clip", "latent: per-frame distance   1.98"),
    ("Real clips are 0.03 from the reference", "s03_video_distance", "real: video distance   0.03"),
    ("The frozen clip is now at 3.61 and the frame model at 6.52", "s03_video_distance",
     "frozen: video distance   3.61"),
    ("The frozen clip is now at 3.61 and the frame model at 6.52", "s03_video_distance",
     "per-frame: video distance   6.52"),
    ("both worse than the two video models, 2.07 and 1.94", "s03_video_distance", "video: video distance   2.07"),
    ("both worse than the two video models, 2.07 and 1.94", "s03_video_distance", "latent: video distance   1.94"),
    ("Real clips move 0.54 to 1.29 pixels a frame", "s04_motion",
     "reference: flow speed 10/50/90 % 0.54 1.12 1.29 px a frame"),
    ("the frame model's speed spreads from 0.18 to 4.08", "s04_motion",
     "per-frame: flow speed 10/50/90 % 0.18 1.69 4.08 px a frame; motion distance 1.16"),
    ("the video models are 0.46 and 0.29 from real", "s04_motion",
     "video: flow speed 10/50/90 % 0.19 1.09 2.14 px a frame; motion distance 0.46"),
    ("the video models are 0.46 and 0.29 from real", "s04_motion",
     "latent: flow speed 10/50/90 % 0.28 0.77 1.33 px a frame; motion distance 0.29"),
    ("the motion distance, 1.03", "s04_motion", "frozen: flow speed 10/50/90 % 0.00 0.00 0.00 px a frame; motion distance 1.03"),
    ("a median of 1.12 pixels a frame", "s04_motion", "0.54 1.12 1.29"),
    ("Real clips score 0.996", "s05_rank", "real |      0.02    0.03    0.00        0.996 | [1, 1, 1, 2]"),
    ("the frozen clip scores exactly 1", "s05_rank", "frozen |      0.12    3.61    1.03        1.000 | [2, 4, 4, 1]"),
    ("the frame model, whose frames share nothing, scores 0.599", "s05_rank",
     "per-frame |      0.28    6.52    1.16        0.599 | [3, 5, 5, 5]"),
    ("chapter~2's model, whose squares change shade, 0.949", "s05_rank",
     "video |      2.73    2.07    0.46        0.949 | [5, 3, 3, 4]"),
    ("rank the five alike: real, latent, video, frozen, frame model", "s05_rank",
     "latent |      1.98    1.94    0.29        0.993 | [4, 2, 2, 3]"),
    ("agrees with each of them at $+0.2$ and puts 4 of the 10 pairs in the other order", "s06_disagree",
     "per-frame vs video      : rank correlation +0.2, 4 of 10 pairs in the other order"),
    ("The video and motion distances agree completely", "s06_disagree",
     "video vs motion     : rank correlation +1.0, 0 of 10 pairs in the other order"),
    ("On 64 clips, real clips are 1.39 from real clips, with a spread of 0.63, and the two models 3.29 and 3.17",
     "s07_sample_size", "   64 |   1.39 +-  0.63    3.29 +-  0.61    3.17 +-  0.79"),
    ("The bias falls to 0.03 at 2\\,048 clips", "s07_sample_size",
     " 2048 |   0.03 +-  0.00    2.07 +-  0.00    1.94 +-  0.00"),
    ("Even at 1\\,024 clips the spread, 0.11 and 0.13", "s07_sample_size",
     " 1024 |   0.06 +-  0.02    2.09 +-  0.11    1.95 +-  0.13"),
    ("chapter~2's model now beats chapter~3's, 11.59 against 12.44", "s08_features_matter",
     "untrained features 11.59 x 1e-5"),
    ("chapter~2's model now beats chapter~3's, 11.59 against 12.44", "s08_features_matter",
     "untrained features 12.44 x 1e-5"),
    ("real clips are closest, 1.34 in units of $10^{-5}$, against 11.59 to 31.06", "s08_features_matter",
     "untrained features  1.34 x 1e-5"),
    ("at 31.06 and 23.44", "s08_features_matter", "untrained features 31.06 x 1e-5"),
    ("at 31.06 and 23.44", "s08_features_matter", "untrained features 23.44 x 1e-5"),
    ("prefers chapter~3's model over chapter~2's in 75\\,\\% of pairs; the sharpness rule prefers chapter~2's in 85\\,\\%",
     "s09_rater", "video over latent   : motion rule  25%, sharpness rule  85%"),
    ("pick the motion rule's winner in 9 of 10 pairs, the per-frame distance the sharpness rule's in 8",
     "s09_rater", "video agrees with the motion rule on 9 of 10 pairs, with the sharpness rule on 4"),
    ("pick the motion rule's winner in 9 of 10 pairs, the per-frame distance the sharpness rule's in 8",
     "s09_rater", "per-frame agrees with the motion rule on 5 of 10 pairs, with the sharpness rule on 8"),
    ("the consistency score with neither, at 6 and 7 of 10", "s09_rater",
     "consistency agrees with the motion rule on 6 of 10 pairs, with the sharpness rule on 7"),
    ("calls it a tie with real clips, 50\\,\\%", "s09_rater", "real over frozen   : motion rule 100%, sharpness rule  50%"),
    ("needs 23 comparisons to separate the models; one who errs on 30\\,\\% of them needs 183", "s10_rater_noise",
     "rater noise 0.0: win rate 0.75,    23 comparisons,  97% of 1,000 studies separate them"),
    ("needs 23 comparisons to separate the models; one who errs on 30\\,\\% of them needs 183", "s10_rater_noise",
     "rater noise 0.3: win rate 0.60,   183 comparisons,  94% of 1,000 studies separate them"),
    ("the motion distance from 128, and the video distance needs more than 1\\,024", "s11_card",
     "      video | whole clips          | 4 of 5            | > 1,024"),
    ("the motion distance from 128, and the video distance needs more than 1\\,024", "s11_card",
     "     motion | flow, frame to frame | 4 of 5            |     128"),
    ("The consistency score ranks the still clip first, the per-frame distance second", "s11_card",
     "consistency | pairs of frames      | 1 of 5            |      64"),
    ("The consistency score ranks the still clip first, the per-frame distance second", "s11_card",
     "  per-frame | frames, pooled       | 2 of 5            |      64"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_arithmetic_in_the_prose():
    assert 20 < 2.73 / 0.12 < 25  # "over twenty times"
    assert 2.73 / 0.02 > 100  # "more than a hundred times further"
    assert round(2.07 - 1.94, 2) == 0.13 and 1.39 / 0.13 > 10  # "ten times the gap"
    assert 0.6 / 0.13 > 4.5  # "five times that gap again"
    assert 74 <= 0.29 * 256 and 1.39 * 64 <= 89 and 74 <= 0.60 * 128 <= 89
    assert round(183 / 23) == 8  # "eight times longer"
    assert round(1 - 6 * 16 / 120, 6) == 0.2


def test_ratios_and_shares_from_the_csvs():
    speeds = (ROOT / "figdata/generative-media/05-measuring-video-models/speeds.csv").read_text().splitlines()
    last = speeds[-1].split(",")
    assert last[0] == "2.95" and round(100 * float(last[2])) == 29  # "29 % of its pairs in the last bin"
    assert "with 29\\,\\% of its pairs in the last bin" in TEX
