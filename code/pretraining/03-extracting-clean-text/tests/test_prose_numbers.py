"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/03-extracting-clean-text.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("Of 3\\,212 characters, 2\\,427 are left", "s01_regex", "3212 characters of HTML, 2427 left"),
    ("still running when the watchdog stops it after 5 seconds", "s02_hang", "still running after 5 s, stopped"),
    ("with 215 characters and without the article", "s03_parser", "broken page: 215 characters left"),
    ("1\\,856 characters in 15 lines", "s04_blocks", "1856 of text in 15 lines"),
    ("Recall 0.944 and precision 0.414", "s05_gold", "precision 0.414, recall 0.944"),
    ("Of 62\\,716 lines extracted, 25\\,937 are gold", "s05_gold", "62716 lines extracted, 27476 lines of gold, 25937"),
    ("appear more than 1\\,100 times each", "s05_gold", " 1184 x Courses"),
    ("lifts precision from 0.414 to about 0.707", "s06_density", "at most 0.50: precision 0.707  recall 0.905"),
    ("lift precision to 0.934 at a recall of 0.903", "s07_site", "+ text the site repeats          0.934   0.903"),
    ("brings back 53.5\\,\\% of the reference lists", "s07_site", "0.926            0.535"),
    ("precision rises from 0.735 to 0.934", "s07_site", "+ links inside <article>         0.735"),
    ("12\\,686 characters become a PDF of 8\\,860 bytes and three pages", "s08_pdf_make", "12,686 characters of text became a PDF of 8,860 bytes, 3 pages"),
    ("258 positioned strings", "s09_pdf_read", "258 positioned strings"),
    ("Word recall 0.993. Pair recall 0.886. Sentences whole: 0.083", "s10_braid", "word recall 0.993, pair recall 0.886, sentences whole 0.083"),
    ("Pair recall 0.987 and 89.2\\,\\% of sentences whole; 16 lines", "s11_columns", "pair recall 0.987, sentences whole 0.892"),
    ("All 16 broken words are known and joined", "s12_hyphen", "hyphens kept at a line end: []"),
    ("The repair changes 152 pages, all planted", "s13_mojibake", "the repair changes 152 pages: 152 of the 202 planted"),
    ("lifts line recall from 0.600 to 0.802", "s13_mojibake", "mojibake (202)         0.600     0.802"),
    ("for an apostrophe 453 times", "s13_mojibake", "453 times"),
    ("Of the 16 pages that lie about their charset, 14 are not valid UTF-8", "s13_mojibake", "14 pages are not UTF-8 though their header says so; the crawl planted 16"),
    ("0.403 and 0.513", "s13_mojibake", "charset_lie (16)       0.403"),
    ("none of the 2\\,007 soft hyphens or 458 zero-width spaces", "s14_invisible", "soft hyphen                     2007      2007  2007"),
    ("none of the 2\\,007 soft hyphens or 458 zero-width spaces", "s14_invisible", "zero width space                 458       458   458"),
    ("from 0.513 to 0.946", "s14_invisible", "invisible (407)        0.513     0.513     0.513     0.946"),
    ("The 213 no-break spaces in the HTML", "s14_invisible", "no-break space                   213         0     0"),
    ("the clean pages' 0.974", "s14_invisible", "clean (2507)           0.974"),
    ("mojibake 2.3\\,\\%, invisible characters 2.5\\,\\%, entities left as text 2.0\\,\\%", "s15_tokens", "mojibake                     95,867           510.6    2.3%"),
    ("936 of them in this sample, and mojibake makes it 2\\,422", "s15_tokens", "2,422"),
    ("187\\,764 characters", "s15_tokens", "187,764 characters"),
    ("is 3.148, against 3.143 and 3.138", "s16_waits", "one page in 4 broken      1    3.148"),
    ("17.8\\,\\% of the apostrophes", "s16_waits", "129     17.8%"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert round(0.926 - 0.903, 3) == 0.023 and "for 0.023 of recall" in TEX
    assert round(0.178 * 129) == 23 and "23 of its 129 apostrophes" in TEX
    assert 202 - 152 == 50 and "the other 50 have no character outside ASCII" in TEX
    assert max(0.974 - x for x in (0.870, 0.925, 0.946)) < 0.11 and "within 0.11 of the clean" in TEX
