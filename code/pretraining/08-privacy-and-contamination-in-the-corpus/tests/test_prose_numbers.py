"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/08-privacy-and-contamination-in-the-corpus.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("486 of 4\\,178 pages carry records", "s01_records", "4,178 pages with text; 486 carry planted records"),
    ("996 names, 1\\,003 e-mail addresses, 749 telephone numbers, 91 card numbers that pass the checksum and 78 that do"
     " not", "s01_records", "{'card': 91, 'card_invalid': 78, 'email': 1003, 'name': 996, 'phone': 749}"),
    ("1\\,003 e-mail matches, 956 telephone matches and 169 card matches", "s02_regex",
     "{'phone': 956, 'card': 169, 'email': 1003}"),
    ("E-mail: precision and recall 0.365", "s03_score", " email  1,003    637     637      0.365   0.365"),
    ("Telephone: recall 1.000, precision 0.783. Cards: recall 1.000, precision 0.538", "s03_score",
     " phone    956    207       0      0.783   1.000"),
    ("Cards: recall 1.000, precision 0.538", "s03_score", "  card    169     78       0      0.538   1.000"),
    ("The commonest wrong telephone numbers are 9192631770, 100-15-30-35 and 149 600 000", "s03_score",
     "[('phone', 'content', \"'9192631770'\"), ('phone', 'content', \"'100-15-30-35'\"), ('phone', 'content',"
     " \"'149 600 000'\")"),
    ("finds every address and gets 637 of them wrong", "s03_score", " email  1,003    637     637"),
    ("telephone 0.989, its 8 wrong matches all the caesium frequency", "s04_luhn",
     " phone    757      8       0      0.989   1.000"),
    ("telephone 0.989, its 8 wrong matches all the caesium frequency", "s04_luhn",
     "commonest wrong matches: [('phone', 'content', \"'9192631770'\")]"),
    ("Names: recall 1.000, precision 0.307", "s05_names", "  name  3,242  2,246       0      0.307   1.000"),
    ("2\\,169 wrong names, 867 distinct; 926 of 2\\,612 pages would lose text", "s05_names",
     "wrong names on subject pages: 2,169, 867 distinct; 926 of 2,612 subject pages would lose text"),
    ("\\emph{One Quant}, \\emph{Creative Commons}, \\emph{Monte Carlo}, \\emph{New York}, \\emph{United States}",
     "s05_names", "['one quant', 'creative commons', 'the year', 'monte carlo', 'new york', 'united states',"),
    ("precision 1.000 except telephone, 0.989. The only wrong matches are the eight caesium frequencies", "s06_lab",
     "wrong matches: [('phone', 'content', \"'9192631770'\", 8)]"),
    ("precision 1.000 except telephone, 0.989", "s06_lab", "  name    996      0       0      1.000   1.000"),
    ("Before scrubbing, 100 of the 486 pages are in 48 clusters of near duplicates", "s07_scrub",
     "before scrubbing: 48 clusters of near duplicates, 100 of 486 pages in them"),
    ("after, 135 in 49", "s07_scrub", "after scrubbing: 49 clusters of near duplicates, 135 of 486 pages in them"),
    ("Distinct paragraphs fall from 2\\,811 to 1\\,880", "s07_scrub",
     "distinct paragraphs: 2,811 before, 1,880 after; commonest after: ('<NAME>, volunteer. E-mail: <EMAIL>. Phone:"
     " <PHONE>.', 91)"),
    ("Dropping the scrubbed contact paragraphs leaves 446 pages and the original 48 clusters", "s07_scrub",
     "contact paragraphs dropped: 446 pages left, 48 clusters, 100 pages in them"),
    ("The check of the training split finds nothing", "s10_val", "check of the training split after scrubbing: 0 spans"),
    ("The validation split, 544 pages, holds 83 names, 85 e-mail addresses and 59 telephone numbers on 39 pages",
     "s10_val", "validation split: 544 pages, 39 with personal data, {'name': 83, 'email': 85, 'phone': 59}"),
    ("26 pages carry the canary, of 60 quiz pages", "s11_canary", "pages carrying the canary: 26; pages of quiz items: 60"),
    ("119 of the 300 benchmark items are written word for word somewhere in the crawl: 94 on a page with the canary, 106"
     " on a page without it, and 25 only there", "s11_canary", "119 of 300; on a page with the canary: 94; on a page"
     " without it: 106, of which only there: 25"),
    ("Every item leaked word for word is flagged exact, at every count", "s12_contam",
     " word for word   1,000          10/10          0/10"),
    ("Of the reworded items, 3 are flagged exact and none near", "s12_contam",
     "      reworded   1,000           3/10          0/10"),
    ("Of the 250 items that never leaked, 67 rectangles are flagged exact and 69 other items near", "s12_contam",
     "never leaked, flagged exact: 67 of 250, by first words: {'A rectangle': 67}"),
    ("69 clean items are flagged near", "s12_contam",
     "never leaked, flagged near: 69 of 250, by first words: {'How many': 31, 'What is': 38}"),
    ("\\emph{Add 65 and 75.} shares no trigram with \\emph{What is 65 + 75?}", "s12_contam",
     "a reworded item: Q: Add 65 and 75. A: 140  the test item: Q: What is 65 + 75? A: 140"),
    ("0 spans left after scrubbing, 26 pages removed for the canary, 120 exact and 145 near benchmark items", "s14_report",
     "benchmark items in what is left: 120 exact and 145 near of 300"),
    ("0 spans left after scrubbing, 26 pages removed for the canary", "s14_report", "left after scrubbing: 0 spans"),
    ("0 spans left after scrubbing, 26 pages removed for the canary", "s14_report", "pages removed for the canary: 26"),
    ("11\\,110 planted sentences, 15.4\\,\\% of the training tokens", "s08_recite",
     "11,110 planted sentences, 15.4% of the 4,385,439 training tokens"),
    ("of the ten copied 1\\,000 times, about 467 readings each, it writes 5 e-mail addresses and 6 telephone numbers",
     "s08_recite", "  1,000     467.0             5/10            6/10"),
    ("the model writes no record copied 1, 10 or 100 times", "s08_recite", "    100      46.7             0/10            0/10"),
    ("The loss on held-out real text is 3.303", "s08_recite", "loss on held-out real text: 3.303"),
    ("After scrubbing, the model writes no record at any number of copies", "s09_after",
     "  1,000             0/10            0/10"),
    ("it writes the template: \\texttt{<NAME> can be reached at <EMAIL> or <PHONE>.}", "s09_after",
     "from a blank line -> <NAME> can be reached at <EMAIL> or <PHONE>."),
    ("3.286 against 3.303", "s09_after", "loss on held-out real text: 3.286"),
    ("Exact match 1.000 on the ten items copied 1\\,000 times", "s13_inflate", "word for word, 1,000 copies   10        1.000"),
    ("0.000 on those copied 1, 10 or 100 times", "s13_inflate", "word for word, 100 copies   10        0.000"),
    ("and 0.100 on the reworded items", "s13_inflate", "  reworded, 1,000 copies   10        0.100"),
    ("0.013, 0.000 and 0.015 on the sums, conversions and rectangles that never leaked", "s13_inflate",
     "   never leaked: What is  152        0.013"),
    ("0.013, 0.000 and 0.015 on the sums, conversions and rectangles that never leaked", "s13_inflate",
     "never leaked: A rectangle   67        0.015"),
    ("The benchmark score is 0.047, and 0.012 without the fifty leaked items", "s13_inflate",
     "the benchmark score: 0.047; without the 50 leaked items: 0.012"),
    ("the model's score on the whole test is 0.047, four times its 0.012", "s13_inflate",
     "the benchmark score: 0.047; without the 50 leaked items: 0.012"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert 2811 - 1880 == 931 and 135 - 100 == 35 and "Thirty-five more pages join clusters" in TEX
    assert 94 + 106 - 119 == 81 and "81 are also on the 34 quiz pages" in TEX
    assert 81 - 67 == 14 and "14 are rectangles flagged by their template" in TEX
    assert round(119 / 300, 2) == 0.40 and "two fifths of it is in the crawl by chance" in TEX
    assert 926 / 2612 > 1 / 3 and "more than a third of the subject pages lose words" in TEX
    assert 1003 - 637 == 366 and round(366 / 1003, 3) == 0.365
    assert round(0.047 / 0.012) == 4 and round(3.303 - 3.286, 3) == 0.017
