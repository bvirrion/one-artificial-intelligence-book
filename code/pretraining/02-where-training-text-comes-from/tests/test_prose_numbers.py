"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/02-where-training-text-comes-from.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("its Content-Length of 3\\,293 is the 3\\,212 bytes", "s01_record", "Content-Length: 3293"),
    ("its Content-Length of 3\\,293 is the 3\\,212 bytes", "s01_record", "3212 bytes, starting"),
    ("343 bytes, one record, and no error", "s02_count", "343 bytes of records, 1 record(s)"),
    ("4\\,279 records: 3\\,872 HTML pages, 278 robots files, 48 PDFs", "s03_count", "status 200  text/plain         278"),
    ("4\\,279 records: 3\\,872 HTML pages", "s03_count", "iter_warc reads 4279 records"),
    ("3\\,132 of them are articles, 520 are junk", "s03_count", "content       3132"),
    ("missing on 662 English pages and wrong on 84 of the 315", "s04_languages", "en         3557          2895             0        662"),
    ("27 of our 45 Arabic pages", "s04_languages", "ar           45            18            27          0"),
    ("Of 4\\,000 pages, 634 are closed", "s05_robots", "optout          38    512     512                  0"),
    ("gets five of them wrong", "s05_robots", "pattern         30    397       5                  5"),
    ("38 sites shut our crawler out, 54 shut out", "s06_rules", "shuts 'ExampleAIBot' out of 54 of 278 sites"),
    ("Of 225 pages that reserve text and data mining, robots.txt lets us fetch 202", "s06_rules", "lets us fetch 202 of them"),
    ("1.38 of code", "s08_profile", "code               1.38"),
    ("Code is the easiest source per token, at 2.296 nats, and nearly the hardest per character, at 1.669", "s09_entropy", "code             2.296     1.669"),
    ("the best other source is 4.39 nats worse on code, and 3.68 worse", "s10_cross", "gap 4.39"),
    ("the best other source is 4.39 nats worse on code, and 3.68 worse", "s10_cross", "gap 3.68"),
    ("The web source scored 3.098", "s09_entropy", "web              3.098"),
    ("scored at 0.860 nats per token. Without them, the source scores 3.226", "s11_boilerplate", "template dropped  3.226"),
    ("Footers are 3.1\\,\\% of the characters and a newsletter box 1.8\\,\\%", "s11_boilerplate", "70 paragraphs,  1.8%"),
    ("Scikit-learn tags 365 of its 807 text files", "s12_spdx", "scikit-learn      807     365"),
    ("numpy tags none of its 980 text files", "s12_spdx", "numpy             980       0"),
    ("agrees with the plant on all 1\\,706 open pages", "s13_licences", "by_tag_and_footer       1706   1706      0       0"),
    ("91 pages talk about Creative Commons licences in their text, and a CC licence applies to 48", "s13_licences", "applies to 48 of them"),
    ("5\\,100 records", "s14_manifest", "5100 records in manifest.jsonl"),
    ("keeps 10.52 of 13.39 million characters", "s14_manifest", "robots, tdm obeyed      10.52   7.35"),
    ("keeps 3.04 million characters of pages", "s14_manifest", "and commercial           3.04   0.00   2.04   0.00"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_subject_gaps_quoted_are_the_printed_range():
    gaps = [float(line.split("gap ")[1]) for line in (OUT / "s10_cross.txt").read_text().splitlines() if "gap " in line]
    assert min(gaps[:6]) == 0.56 and max(gaps[:6]) == 0.98 and "between 0.56 and 0.98" in TEX


def test_template_inflation():
    assert round(3.226 - 3.098, 3) == 0.128 and "0.128 nats easier" in TEX
