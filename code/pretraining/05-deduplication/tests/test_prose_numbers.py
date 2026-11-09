"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/05-deduplication.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Every exact copy has the same bytes as its original. After extraction, only 60 of the 220 have the same text", "s01_exact", "exact              220         220         60"),
    ("Of the pages that are not copies, 120 share their text because it is empty", "s01_exact", "other pages with a twin text: 162, of which empty 120"),
    ("The copy kept its original site's footer", "s02_lines", "\\xa9 2026 Quiet Beacon. All rights reserved."),
    ("Removing lines repeated on three pages finds 137 exact copies, and joins 296 pages that are not copies", "s02_lines", "normalised, repeated lines out            137          5          2         10     296"),
    ("142 of 160 code pages lose a line", "s02_lines", "code pages that lose a line to the repeat rule: 142 of 160"),
    ("a sentence about licences on 81 pages", "s02_lines", "Many sites put their text unde'\", 81)"),
    ("on 44 each", "s02_lines", "(\"'    return out'\", 44), (\"'import pathlib'\", 44), (\"'import sys'\", 44)"),
    ("A near copy with 4 changed words in 280 has a Jaccard similarity of 0.865", "s03_shingles", "a near copy: 280 words, 4 of them not in the original; Jaccard of 5-word shingles 0.865"),
    ("Unrelated pages on one subject never exceed 0.036", "s03_shingles", "same subject, unrelated         300  0.000   0.000  0.036"),
    ("the least similar exact copy shares 77.7\\,\\%", "s03_shingles", "exact                           220  0.777   0.964  1.000"),
    ("The chain pages spread from 0 to 1", "s03_shingles", "chain                            20  0.000   0.481  1.000"),
    ("3\\,750 pages have 995\\,681 distinct shingles, and the matrix needs 13.9\\,GiB", "s05_matrix", "3750 pages, 995,681 distinct shingles"),
    ("3\\,750 pages have 995\\,681 distinct shingles, and the matrix needs 13.9\\,GiB", "s05_matrix", "Unable to allocate 13.9 GiB"),
    ("0.859 against 0.865 for the near copy, 0.454 against 0.481 for a chain page", "s06_minhash", "near           0.865                       0.859           0.011"),
    ("0.859 against 0.865 for the near copy, 0.454 against 0.481 for a chain page", "s06_minhash", "chain          0.481                       0.454           0.016"),
    ("The measured rates follow $1 - (1 - s^r)^b$ in every bin", "s08_bands", "   0.4-0.5    435        0.694   0.716        0.018   0.027"),
    ("32 bands of 4 catch every pair above 0.7 and two pairs in five near 0.35", "s08_bands", "   0.3-0.4    616        0.388   0.381"),
    ("32 bands of 4 catch every pair above 0.7 and two pairs in five near 0.35", "s08_bands", "   0.7-0.8    223        1.000   1.000"),
    ("With Python's hash, day 2 finds the original of none of 460 copies", "s09_salted", "salted hash, PYTHONHASHSEED 1 then 2: day 2 finds the original of 0 of 460 copies"),
    ("With the same seed both days, or with BLAKE2b, it finds all 460", "s09_salted", "stable hash, PYTHONHASHSEED 1 then 2: day 2 finds the original of 460 of 460 copies"),
    ("At 0.8, precision 0.958 and recall 0.885", "s10_verify", "      0.8       427          554      0.958   0.885"),
    ("Lowering the threshold to 0.5 raises recall to 0.960 and drops precision to 0.582", "s10_verify", "      0.5       438          990      0.582   0.960"),
    ("The crawl's clusters have 2 to 7 pages", "s11_cluster", "sizes [(2, 379), (3, 44), (4, 2), (5, 1), (7, 1)]"),
    ("first and last revisions have a Jaccard similarity of 0.239", "s11_cluster", "Jaccard of neighbours 0.815, of the first and last 0.239"),
    ("The 100 short pages with one template are one cluster of 100; their headings alone are none", "s11_cluster", "a template of 122 words and a heading of 5: 1 cluster of 100 pages; without the template, 0 clusters"),
    ("Split by page, 70 of 300 validation pages have a copy in training, and score 2.367 bits per character against 3.174 for the rest", "s12_leak", "split by page, deduplicated after: 300 validation pages, 70 with a copy in training"),
    ("Split by page, 70 of 300 validation pages have a copy in training, and score 2.367 bits per character against 3.174 for the rest", "s12_leak", "all 2.986, without a copy 3.174, with a copy 2.367"),
    ("Split by cluster, none do, and validation scores 3.066", "s12_leak", "split by cluster, deduplicated before: 307 validation pages, 0 with a copy in training"),
    ("Split by cluster, none do, and validation scores 3.066", "s12_leak", "all 3.066, without a copy 3.066"),
    ("Plant one paragraph of 439 tokens", "s13_copies", "target 439 tokens; D = 2,048,000 tokens read"),
    ("Recitation is 0.019 at one copy and 30, 0.131 at 300, 0.912 at 1\\,000 and 1 at 3\\,000", "s13_copies", "   1000  10.60%      494.5    0.912    0.006       3.196"),
    ("At 160 readings, recitation is 0.131 against 0.028 for the control", "s13_copies", "    300   3.44%      160.3    0.131    0.028       3.147"),
    ("and at 1\\,224 it recites every token", "s13_copies", "   3000  26.24%     1224.1    1.000    0.011       3.245"),
    ("to 3.196 at 10.6\\,\\% and 3.245 at 26.2\\,\\%", "s13_copies", "  1000  10.60%"),
    ("so one copy is read 0.6 times on average", "s13_copies", "      1   0.01%        0.6    0.019"),
    ("The short paragraph is recited at 0.062 after 169 readings, 0.562 after 504 and 1 after 1\\,269", "s14_exposures", "    300   0.33%      169.2    0.062    0.188       3.145"),
    ("The short paragraph is recited at 0.062 after 169 readings, 0.562 after 504 and 1 after 1\\,269", "s14_exposures", "    900   0.98%      504.1    0.562    0.188       3.162"),
    ("The short paragraph is recited at 0.062 after 169 readings, 0.562 after 504 and 1 after 1\\,269", "s14_exposures", "   2300   2.48%     1268.9    1.000    0.000       3.155"),
    ("Deduplication removes the 2\\,999 extra copies and finds no near duplicate in the books", "s15_after", "23,196 paragraphs: 2,999 exact copies and 0 near duplicates removed"),
    ("Recitation falls to 0.037 and validation to 3.163", "s15_after", "3000 copies, deduplicated    recited 0.037  control 0.023  validation 3.163"),
    ("A clean run of 1\\,475 steps scores 3.275", "s15_after", "no copies, 1475 steps        recited 0.019  control 0.006  validation 3.275"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert 220 - 60 == 160 and 162 - 120 == 42 and "The other 42 are the originals" in TEX
    assert 137 - 60 == 77 and "finds 77 more exact copies" in TEX
    assert (276 - 4 * 5) / (276 + 4 * 5) == pytest.approx(0.865, abs=5e-4)
    assert round(1 - 0.885, 3) * 600 == pytest.approx(69) and "56 of the 69" in TEX
    assert round(3.066 - 2.986, 2) == 0.08 and round(3.174 - 2.367, 1) == 0.8 and "0.8 bits per character better" in TEX
    assert 3750 * 128 * 8 == 3_840_000 and "under four megabytes" in TEX
    assert round((1 / 32) ** 0.25, 2) == 0.42 and round((1 / 16) ** (1 / 8), 2) == 0.71
    assert 1e10 * 128 * 4 / 1e12 == pytest.approx(5.12) and 32 * 1e10 * 16 / 1e12 == pytest.approx(5.12)
    assert round(1e10 * 1.56 / 3750 / 3600, -2) == 1200 and "about 1\\,200 core-hours" in TEX
    assert round(1e10 * (1e10 - 1) / 2 * 33e-6 / 3600 / 24 / 365 / 1e7) == 5 and "about fifty million years" in TEX
    assert 1e6 * (1e6 - 1) / 2 == pytest.approx(5e11, rel=1e-5)
    assert round(2_048_000 * 0.2624 / 439) == 1224
    assert round(3.163 - 3.158, 3) == 0.005 and "within 0.005 of the run with a single copy" in TEX
    assert round(3.245 - 3.158, 3) == 0.087 and round(3.275 - 3.158, 3) == 0.117 and "0.087 nats here against 0.117" in TEX
    assert round(2000 * (1 - 0.2624)) == 1475
