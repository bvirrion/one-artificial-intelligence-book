"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/09-project-from-raw-crawl-to-training-data.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("none of the 80 failed fetches", "s01_goal", "failed fetch: removed 0 of 80, needs 100%"),
    ("622 pages closed by robots.txt", "s01_goal", "closed by robots.txt: removed 0 of 622"),
    ("239 pages in other languages, 485 junk pages, 21 canary pages or 453 copies", "s01_goal",
     "copy of a kept page: removed 0 of 453"),
    ("239 pages in other languages, 485 junk pages", "s01_goal", "junk: removed 0 of 485"),
    ("2\\,865 planted values are left", "s01_goal", "personal data: 2865 planted values left"),
    ("4\\,000 responses in, 3\\,298 out: 622 removed by robots.txt, 40 redirects and 40 pages not found", "s02_read",
     "read: 4,000 in, 3,298 out; removed: {'robots.txt': 622, 'status 301': 40, 'status 404': 40}"),
    ("3\\,261 HTML pages and 37 PDFs", "s02_read", "{'text/html': 3261, 'application/pdf': 37}"),
    ("113 pages have no text left", "s03_extract", "extract   3,298 in  3,185 out  removed: {'empty': 113}"),
    ("On the HTML as fetched, 183 exact copies and 41 near duplicates; on the extracted text, 46 and 342",
     "s04_raw_dedup", "on the HTML as fetched: 183 exact copies, 41 near duplicates"),
    ("on the extracted text, 46 and 342", "s04_raw_dedup", "on the extracted text:  46 exact copies, 342 near"),
    ("81 called Dutch, 47 French, 45 Portuguese, 38 Spanish, 32 Indonesian, 22 Hindi and 20 Arabic", "s05_language",
     "{'fr': 47, 'pt': 45, 'es': 38, 'nl': 81, 'id': 32, 'ar': 20, 'hi': 22}"),
    ("462 pages removed: 151 for digits, 134 by the character model, 125 for repeated lines and 52 too short",
     "s06_quality", "{'perplexity': 134, 'digits': 151, 'repeated_lines': 125, 'chars': 52}"),
    ("349 pages removed: 46 exact copies and 303 near duplicates. 2\\,089 pages remain", "s07_dedup",
     "dedup      2,438 in  2,089 out  removed: {'near': 303, 'exact': 46}"),
    ("253 names, 253 e-mail addresses and 80 telephone numbers scrubbed, no card number, and 256 lines dropped",
     "s08_privacy", "{'<NAME>': 253, '<EMAIL>': 253, '<PHONE>': 80, '<CARD>': 0, 'lines dropped': 256}"),
    ("67 shards: 1\\,933\\,937 tokens of prose and 218\\,416 of code", "s09_shards",
     "67 shards, tokens by stream: {'code': 218416, 'prose': 1933937}"),
    ("The manifest's SHA-256 begins \\texttt{9c0cc29c}", "s09_shards", "SHA-256: 9c0cc29c"),
    ("451 pages had mojibake or invisible characters repaired", "s10_report", "{'mojibake or invisible': 451}"),
    ("Every page is accounted for, once", "s10_report", "conservation: every page accounted for, once"),
    ("The funnel ends at 2\\,184 pages, but 2\\,202 are kept", "s11_twice_counted",
     "4,000 pages: 2,184 out and 1,816 removed; 4,000 fates, 2,202 kept"),
    ("Two manifests, \\texttt{f3cbfffc} and \\texttt{2544abd3}", "s12_twice", "manifest f3cbfffc"),
    ("Two manifests, \\texttt{f3cbfffc} and \\texttt{2544abd3}", "s12_twice", "manifest 2544abd3"),
    ("The same manifest, \\texttt{9c0cc29c}, in both processes", "s13_same_bytes",
     "PYTHONHASHSEED=2: manifest 9c0cc29c1f0ed755"),
    ("The full pipeline passes", "s14_mutants", "none              none: the test passes"),
    ("Without robots.txt, 449 closed pages are kept", "s14_mutants", "removed 173 of 622"),
    ("without extraction, 90 copies", "s14_mutants", "copy of a kept page: removed 177 of 267"),
    ("all 239 pages in other languages, and junk falls to 0.76", "s14_mutants",
     "other language: removed 0 of 239, needs 95%; junk: removed 368 of 485"),
    ("junk falls to 0.26, 18 canary pages are kept and 78 planted values", "s14_mutants",
     "junk: removed 124 of 485, needs 80%; canary: removed 3 of 21, needs 100%; personal data: 78 planted values"),
    ("without deduplication, 356 copies", "s14_mutants", "copy of a kept page: removed 16 of 372"),
    ("without privacy, 539 planted values", "s14_mutants", "personal data: 539 planted values left"),
    ("0.839 of the junk and 0.966 of the copies. 25 of 1\\,969 English articles are lost", "s15_unseen",
     "junk                     647      543  0.839     80%"),
    ("0.839 of the junk and 0.966 of the copies", "s15_unseen", "copy of a kept page      234      226  0.966     90%"),
    ("25 of 1\\,969 English articles are lost", "s15_unseen", "English articles lost  1,969       25  0.013"),
    ("The last record does not parse and is counted", "s15_unseen", "[(9368972, 'gzip member cut short')]"),
    ("Every target is met", "s15_unseen", "acceptance test: 0 failures"),
    ("3\\,480\\,744 tokens, the loss on held-out real text is 3.541", "s16_train",
     "extracted pages, no filter    3,480,744 tokens  loss on held-out real text 3.541"),
    ("2\\,152\\,353 tokens, it is 3.341", "s16_train",
     "the pipeline's shards         2,152,353 tokens  loss on held-out real text 3.341"),
    ("0.505 come from the books, 0.049 from code and 0.445 from prose", "s17_mix",
     "{'books': 0.505, 'code': 0.049, 'prose': 0.445}"),
    ("76.8\\,\\% of the long lines of the web text are also in the books", "s17_mix",
     "11,044; also in the books: 8,486 (76.8%)"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert 622 - 173 == 449 and 267 - 177 == 90 and 372 - 16 == 356 and 21 - 3 == 18
    assert round(368 / 485, 2) == 0.76 and round(124 / 485, 2) == 0.26
    assert 4000 - 702 - 113 - 285 - 462 - 349 == 2089 and 622 + 40 + 40 == 702
    assert 2202 - 2184 == 18 and "the last one is wrong by 18" in TEX
    assert 38 + 43 == 81 and "38 are Dutch and 43 are gibberish" in TEX
    assert 15 + 6 == 21 and "15 for their digits and 6 by the character model" in TEX
    assert 180 + 60 + 20 == 260 and "220 exact copies and 260 edited or reworded ones" in TEX
    assert round(1 - 2152353 / 3480744, 2) == 0.38 and "38\\,\\% smaller and gives a loss lower by 0.20" in TEX
    assert round(3.541 - 3.341, 2) == 0.20 and 0.20 / 0.006 > 30
    assert max(2048000 * 0.45 / 1933937, 2048000 * 0.05 / 218416, 2048000 * 0.5 / 3711939) < 1
    assert "each stream is read less than once" in TEX
