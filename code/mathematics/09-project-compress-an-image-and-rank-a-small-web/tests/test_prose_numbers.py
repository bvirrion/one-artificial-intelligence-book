"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
# Term links (\omterm{label}{text}) are unwrapped first: the prose is checked as the reader sees it.
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1",
                    (ROOT / "parts/mathematics/09-project-compress-an-image-and-rank-a-small-web.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("A matrix of 273\\,280 numbers", "s01_photo", "numbers: 273280"),
    ("carries 91.5\\% of the squares", "s02_spectrum", "0.9149"),
    ("At rank 20, a ratio of 12.8 and an error of 13.6\\%", "s03_rank_k", "20         21360    12.8          0.1364"),
    ("at 299.9, comes back as 43", "s05_no_clip", "rebuilt 299.9, wrapped 43, clipped 255"),
    ("on 4\\,956 pixels", "s05_no_clip", "outside 0 to 255: 4956"),
    ("Rank 20 falls from 12.8 to 3.2, and rank 50 from 5.1 to 1.3", "s06_bytes", "honest ratio 3.2"),
    ("Rank 20 falls from 12.8 to 3.2, and rank 50 from 5.1 to 1.3", "s06_bytes", "honest ratio 1.3"),
    ("by 7 to 36~dB", "s07_jpeg", "18.39      22       21329      25.42"),
    ("by 7 to 36~dB", "s07_jpeg", "23.48     100      201216      59.32"),
    ("has size 0.773", "s09_power", "0.773"),
    ("the total falls to 0.02 in 200 steps", "s10_dangling", "step 200: total 0.022352"),
    ("{0\\\\0.135}", "s12_damping", "[0.135 0.134 0.274 0.16  0.087 0.116 0.076 0.019]"),
    ("{7\\\\0.019}", "s12_damping", "[0.135 0.134 0.274 0.16  0.087 0.116 0.076 0.019]"),
    ("170 chapters, 832 links, 25 steps", "s13_real", "chapters: 170  links: 832"),
    ("170 chapters, 832 links, 25 steps", "s13_real", "steps to 1e-10: 25"),
    ("with 38 links, is sixth by rank, behind one with only 9", "s14_in_degree", "6   38  g3/04-sharing-and-division"),
    ("the correlation over all chapters is 0.972", "s14_in_degree", "rank correlation with in-degree: 0.972"),
    ("by a factor of 6 at $d = 0.85$, and by a factor of 76 at $d = 0.99$", "s16_iterations", "0.85    141.7        25"),
    ("by a factor of 6 at $d = 0.85$, and by a factor of 76 at $d = 0.99$", "s16_iterations", "0.99   2291.1        30"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"
