"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/pretraining/04-filtering-and-quality.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off
OUT = HERE / "outputs"

CLAIMS = [
    ("keeps 61.5\\,\\% of the text, and 9.1\\,\\% of the mathematics", "s01_one_line", "all           8,110,973   4,984,790   61.5%"),
    ("keeps 61.5\\,\\% of the text, and 9.1\\,\\% of the mathematics", "s01_one_line", "math            685,220      62,035    9.1%"),
    ("and 36.3\\,\\% of physics", "s01_one_line", "physics         810,547     294,215   36.3%"),
    ("the same 473 paragraphs", "s02_lang", "473 paragraphs per language, 378 to train"),
    ("English gets 95 of 95 held-out paragraphs right and every other language 94", "s02_lang", "en: 95 of 95"),
    ("English gets 95 of 95 held-out paragraphs right and every other language 94", "s02_lang", "ar: 94 of 95"),
    ("Accuracy is 0.879 at 10 characters, 0.961 at 20 and 0.987 at 40", "s03_length", "10  0.81  0.87  0.86  0.78  0.87  0.87  0.98  0.98 0.879"),
    ("Accuracy is 0.879 at 10 characters, 0.961 at 20 and 0.987 at 40", "s03_length", "0.961"),
    ("Accuracy is 0.879 at 10 characters, 0.961 at 20 and 0.987 at 40", "s03_length", "0.987"),
    ("Portuguese read as Spanish is the commonest error", "s03_length", "[('pt->es', 4)"),
    ("The paragraph that always fails is empty", "s03_length", "the paragraph every language gets wrong: '', called ('en', 0.125)"),
    ("the header is wrong on 466 English pages and on 27 of 45 Arabic ones", "s04_crawl", "en           2817    2351   2817"),
    ("the header is wrong on 466 English pages and on 27 of 45 Arabic ones", "s04_crawl", "ar             45      18     45"),
    ("only Indonesian is never mislabelled", "s04_crawl", "id             45      45     45"),
    ("All 160 pages of Python are called English, with a posterior that rounds to 1", "s04_crawl", "the 160 pages of Python are called {'en': 160}, with a confidence of at least 1.0000"),
    ("stops the script with a division by zero", "s05_features", "ZeroDivisionError: division by zero"),
    ("word salad has lines of 1\\,140 characters", "s06_table", "1140.25"),
    ("Spam repeats 92\\,\\% of its lines", "s06_table", "spam          100     0      0.78      0.02      4.71    106.17      0.13      0.92"),
    ("Hindi has a letter share of 0.47, against 0.74 to 0.80", "s06_table", "hi             45     0      0.47"),
    ("Listings are a fifth digits", "s06_table", "listing        80     0      0.49      0.20"),
    ("86.4\\,\\% of what the score removes is junk and it finds 87.7\\,\\% of the junk", "s07_score", "precision on junk 0.864, recall 0.877"),
    ("It removes 15 of 803 articles and 22 of 34 pages of word salad", "s07_score", "prose 15/803, code 0/48, salad 22/34"),
    ("Articles score 2.81 bits per character at the median", "s08_perplexity", "prose       2655   2.52    2.81   3.20"),
    ("The best $F_1$ is 0.783, at 3.6 bits per character: 70\\,\\% of the junk removed, 88.8\\,\\% precision, 46 articles lost", "s09_sweep", "       3.6         0.700      0.888             46"),
    ("still loses the same 18 articles", "s09_sweep", "       4.5         0.558      0.942             18"),
    ("removes 1.7\\,\\% of the articles and 3.0\\,\\% of those heavy in mathematics", "s10_removed", "maths in prose    1205            3.0%"),
    ("It removes 99.4\\,\\% of the code", "s10_removed", "code               160           99.4%"),
    ("the same margin of 0.80 bits, each language loses 3.2 to 7.4\\,\\%", "s10_removed", "the threshold is 0.80 bits above typical English"),
    ("the same margin of 0.80 bits, each language loses 3.2 to 7.4\\,\\%", "s10_removed", "id                 94         100.0%       7.4%"),
    ("3.16 bits per character for Indonesian and 4.40 for Arabic", "s10_removed", "id 3.16, hi 3.87, ar 4.40"),
    ("0.8\\,\\% of the mathematics articles, 3.9\\,\\% of physics and 25.1\\,\\% of biology", "s11_blocklist", "biology       366       92   25.1%  drugs 32, attack 18"),
    ("Quantitative finance loses 3.7\\,\\%", "s11_blocklist", "quant        1024       38    3.7%"),
    ("The rules remove 471 pages, 2 of 40 sampled wanted", "s12_audit", "rules                   471       2/40"),
    ("The English model removes 1\\,048, and 19 of 40 sampled are wanted", "s12_audit", "English model          1048      19/40"),
    ("Per language, 12 of 40", "s12_audit", "model per language      738      12/40 [0.18, 0.45]"),
    ("from 315 removed of 315 to 3", "s12_audit", "3/315 [0.00, 0.03]"),
    ("extracted crawl\\\\3\\,872 pages, 7\\,291\\,057 characters", "s12_audit", "start                      3872   7,291,057"),
    ("after the rules\\\\3\\,401 pages, 6\\,849\\,502 characters", "s12_audit", "rules                      3401   6,849,502"),
    ("after the model per language\\\\3\\,048 pages, 6\\,145\\,402", "s12_audit", "model per language         3048   6,145,402"),
    ("the loss on mathematics rises from 3.162 to 4.997", "s13_effect", "the one-line filter    2,169,239   4.997   3.525"),
    ("3.525 against 3.534", "s13_effect", "everything             3,710,719   3.162   3.534    3.554"),
    ("After the blocklist, biology rises from 3.554 to 3.613", "s13_effect", "the blocklist          3,138,298   3.143   3.571    3.613"),
    ("Junk removed at 0.79 to 0.86", "s14_lab", "junk                520      431  [0.794, 0.859]"),
    ("code, 10 of 160 removed, is over it", "s14_lab", "code                160       10  [0.034, 0.111]  OVER"),
    ("27 articles go to the code stream", "s14_lab", "prose pages sent to the code stream: 27"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_derived_numbers():
    assert 2817 - 2351 == 466 and 45 - 18 == 27
    assert 3872 - 3048 == 824 and "removed 824 pages and 1.1 million characters" in TEX
    assert round((7_291_057 - 6_145_402) / 1e6, 1) == 1.1
    assert 3401 - 3048 == 353 and 738 - 353 == 385 and "353 more removed" in TEX
    assert round(1 - 2_169_239 / 3_710_719, 2) == 0.42 and "removed 42\\,\\% of the tokens" in TEX
    assert round(4.997 - 3.162, 1) == 1.8 and "rises by 1.8 nats per token" in TEX
    assert round(1 - 3_138_298 / 3_710_719, 2) == 0.15 and "15\\,\\% of the tokens in all" in TEX
    assert round(3.613 - 3.554, 3) == 0.059 and round(3.571 - 3.534, 3) == 0.037
    assert "Biology's loss rises by 0.059 and prose's by 0.037" in TEX
    assert round(7.80 - 3.6) == 4 and "four bits above the line" in TEX
    assert 34 - 22 == 12 and "a third of the word salad gets through" in TEX
