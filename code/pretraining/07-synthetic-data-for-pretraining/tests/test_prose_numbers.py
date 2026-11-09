"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/07-synthetic-data-for-pretraining.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("The books hold 3\\,012 plus signs", "s01_baseline", "20,196 paragraphs of the books; 3012 plus signs in them"),
    ("G3 completes none of the 300 held-out sums exactly; its loss on held-out real text is 3.249", "s01_baseline",
     "exact match on 300 held-out sums: 0.000"),
    ("its loss on held-out real text is 3.249", "s01_baseline", "loss on held-out real text: 3.249"),
    ("a line takes 9.60 tokens on average. Of 4\\,000 lines drawn, 3\\,139 are distinct", "s02_template",
     "4,000 lines: 9.60 tokens a line; 3,139 distinct"),
    ("Of the 8\\,100 such sums, 300 are set aside", "s02_template", "8,100 pairs: 300 held out, 7,800 in the generator's pool"),
    ("At 5\\,\\%, exact match is 0.007 on held-out sums and 0.007 on sums from the pool; the loss on real text is 3.275",
     "s03_dose", "exact match 0.007 on held-out sums, 0.007 on sums from the pool"),
    ("the loss on real text is 3.275", "s03_dose", "loss on held-out real text: 3.275"),
    ("reaches 0.127 at 35\\,\\% and 0.247 at 50\\,\\%, then 0.940 at 65\\,\\% and 0.970 at 80\\,\\%", "s04_response",
     "   35%          0.127      0.130           3.320"),
    ("reaches 0.127 at 35\\,\\% and 0.247 at 50\\,\\%", "s04_response", "   50%          0.247      0.347           3.406"),
    ("then 0.940 at 65\\,\\% and 0.970 at 80\\,\\%", "s04_response", "   65%          0.940      0.897           3.602"),
    ("The loss on real text rises from 3.258 to 3.859", "s04_response", "   80%          0.970      0.973           3.859"),
    ("The loss on real text rises from 3.258 to 3.859", "s04_response", "   20%          0.007      0.010           3.258"),
    ("Every one of the forty sums is right; three held-out sums in a thousand are. The loss on real text is 3.369",
     "s05_seen", "exact match 1.000 on those sums, 0.003 on held-out sums"),
    ("The loss on real text is 3.369", "s05_seen", "loss on held-out real text: 3.369"),
    ("the loss is 2.876 at 20\\,\\% and 2.236 at 50\\,\\%", "s06_mix_val", "   20%                    2.876           3.258"),
    ("On real text, the same models score 3.258 and 3.406", "s06_mix_val", "   50%                    2.236           3.406"),
    ("The grammar writes 19\\,937 distinct stories in 20\\,000", "s07_stories", "19,937 distinct stories of 20,000 generated"),
    ("Of 1\\,060 sentences the model writes, 0.933 are in the grammar; 0.695 of its stories keep one child and one animal;"
     " 0.005 copy a training story", "s07_stories", "of 1,060 sentences written, 0.933 are in the grammar; 0.695 of the"
     " stories keep one child and one animal; 0.005 copy a training story"),
    ("On real text its loss is 10.477", "s07_stories", "loss on held-out real text: 10.477"),
    ("Trained on the books, a model's loss on real text is 3.249; trained on the books and 204\\,800 tokens of that text,"
     " 3.263", "s08_own_text", "                 the books           3.249"),
    ("trained on the books and 204\\,800 tokens of that text, 3.263", "s08_own_text",
     "the books and its own text           3.263"),
    ("\\emph{bandard} and \\emph{imairs}", "s08_own_text", "bandard selling"),
    ("\\emph{bandard} and \\emph{imairs}", "s08_own_text", "imairs are"),
    ("A random sample of the books has 5\\,990 word types and token entropy 7.625 bits", "s09_generations",
     "     books       5,990    7.625             0.050"),
    ("The loss on real text climbs with each generation: 3.595, 3.808, 3.962, 4.092", "s09_generations",
     "         1      12,206    7.586             0.001           3.595"),
    ("3.595, 3.808, 3.962, 4.092", "s09_generations", "         2      12,490    7.565             0.001           3.808"),
    ("3.595, 3.808, 3.962, 4.092", "s09_generations", "         3      12,551    7.551             0.001           3.962"),
    ("3.595, 3.808, 3.962, 4.092", "s09_generations", "         4      12,498    7.557             0.001           4.092"),
    ("The bigram types fall from 14\\,698 to 7\\,282 in ten generations; one token type is lost", "s10_counted",
     "         0          343        14,698    7.288"),
    ("The bigram types fall from 14\\,698 to 7\\,282 in ten generations; one token type is lost", "s10_counted",
     "        10          342         7,282    7.292"),
    ("The bigram types fall by 2\\,056 in the first generation", "s10_counted", "         1          343        12,642    7.287"),
    ("The detector is right on 0.715 of 2\\,000 held-out windows", "s11_detect", "accuracy 0.715 on 2,000 held-out windows"),
    ("The blank line and fragments of \\LaTeX{} mark generated text", "s11_detect",
     "tokens that most mark generated text: ['\\n\\n', 'le', '$', '{'"),
    ("the full stop marks real text", "s11_detect", "tokens that most mark real text:      ['.'"),
    ("Exact match is 0.073 after a blank line and 0.040 after the header", "s12_marker",
     "exact match on held-out sums: 0.073 after a blank line, 0.040 after the header"),
    ("Of 500 samples written from a blank line, 341 contain the header and 342 a sum", "s12_marker",
     "of 500 free samples of 64 tokens, 341 contain the header and 342 contain a sum"),
    ("The loss on real text is 3.419", "s12_marker", "loss on held-out real text: 3.419"),
    ("At dose 0, seeds 2 and 3 give real-text losses of 3.238 and 3.249", "s13_noise", "    0%     2          0.000           3.238"),
    ("At dose 0, seeds 2 and 3 give real-text losses of 3.238 and 3.249", "s13_noise", "    0%     3          0.000           3.249"),
    ("At 50\\,\\%, exact match is 0.270 and 0.727 against 0.247, and the loss 3.412 and 3.420 against 3.406", "s13_noise",
     "   50%     2          0.270           3.412"),
    ("At 50\\,\\%, exact match is 0.270 and 0.727 against 0.247, and the loss 3.412 and 3.420 against 3.406", "s13_noise",
     "   50%     3          0.727           3.420"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert 90 * 90 == 8100 and 8100 - 300 == 7800
    assert round(0.05 * 2_048_000 / 9.6) == 10_667 and "reads about 10\\,700" in TEX
    assert round(0.2 * 2_048_000 / 9.6, -3) == 43_000 and 5 < 0.2 * 2_048_000 / 9.6 / 7800 < 6
    assert "about 43\\,000 sums, five or six of each pair" in TEX
    assert round(0.2 * 2_048_000) == 409_600 and "410\\,000 tokens of them at 80\\,\\%" in TEX
    assert round(3.859 - 3.249, 2) == 0.61 and "0.61 nats in all" in TEX and "six tenths of a nat" in TEX
    assert round(0.347 - 0.247, 2) == 0.10 and "the pool is ahead by 0.10" in TEX
    assert round(3.275 - 3.258, 3) == 0.017 and "by 0.017" in TEX
    assert round(0.5 * 2_048_000 / 9.6 / 40, -2) == 2700 and "each read about 2\\,700 times" in TEX
    assert round(math.log(528), 2) == 6.27 and "the 6.27 of a model" in TEX
    assert round(1 - 0.695, 3) * 200 == 61 and "61 of its 200 stories" in TEX
    assert round(3.263 - 3.249, 3) == 0.014 and "by 0.014" in TEX
    assert 800 * 256 == 204_800 and 400 * 256 == 102_400 and 102_400 / 3_710_719 < 0.03
    assert round(12_206 / 5_990) == 2
    assert [round(b - a, 2) for a, b in ((3.595, 3.808), (3.808, 3.962), (3.962, 4.092))] == [0.21, 0.15, 0.13]
    assert "by 0.21, 0.15 and 0.13" in TEX
    assert 14_698 - 12_642 == 2056 and round(math.exp(-1), 2) == 0.37
    assert round(341 / 500, 2) == 0.68 and "Two thirds of the samples" in TEX
    seeds0, seeds50 = (3.249, 3.238, 3.249), (3.406, 3.412, 3.420)
    sd = lambda xs: math.sqrt(sum((x - sum(xs) / 3) ** 2 for x in xs) / 2)  # noqa: E731
    assert round(max(seeds0) - min(seeds0), 3) == 0.011 and round(sd(seeds0), 3) == 0.006
    assert round(max(seeds50) - min(seeds50), 3) == 0.014 and round(sd(seeds50), 3) == 0.007
    assert round(sum(seeds50) / 3 - sum(seeds0) / 3, 2) == 0.17 and (sum(seeds50) - sum(seeds0)) / 3 / sd(seeds0) > 20
    assert "span 0.011 nats, a standard deviation of 0.006; at 50\\,\\%, 0.014 and 0.007" in TEX
    z = 1.959964 + 0.841621
    assert round(z, 2) == 2.80 and round(z * sd(seeds0) * math.sqrt(2), 3) == 0.025
    assert round(sd((0.247, 0.270, 0.727)), 2) == 0.27 and math.ceil(2 * (z * 0.27 / 0.1) ** 2) == 115
    assert 115 <= 2 * (z * sd((0.247, 0.270, 0.727)) / 0.1) ** 2 < 116 and "takes about 115 seeds per arm" in TEX
    assert round(3.275 - 3.249, 3) == 0.026 and "the 0.026 between doses 0 and 5\\,\\%" in TEX
    assert round(3.249 - 2.236, 2) == 1.01
