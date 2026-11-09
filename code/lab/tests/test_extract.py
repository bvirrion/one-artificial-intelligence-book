"""lab.extract: blocks and link density, the site's repeated text, PDF strings read by column, and the repairs."""
import random

from lab.crawl import add_invisible, make_pdf, mojibake, smarten
from lab.extract import (
    dehyphenate,
    drop_boilerplate,
    html_blocks,
    html_to_text,
    line_scores,
    normalise,
    pair_recall,
    pdf_strings,
    read_columns,
    repair_mojibake,
    repeated_blocks,
    strip_invisible,
    word_recall,
)

PAGE = """<html><head><title>T</title><style>p {color: red}</style></head><body>
<nav><a href="/">Home</a> <a href="/a">About</a></nav>
<article><h1>A title</h1><p>First   paragraph &amp; more.</p>
<ul><li><a href="/x">A reference</a></li></ul>
<pre>def f():
    return 1
</pre></article><footer>All rights reserved.</footer><script>var x = 1;</script></body></html>"""


def test_blocks_skip_script_and_style_and_keep_code_lines():
    blocks = html_blocks(PAGE)
    texts = [b.text for b in blocks]
    assert "First paragraph & more." in texts
    assert "def f():\n    return 1" in texts
    assert not any("color" in t or "var x" in t for t in texts)
    assert html_to_text(PAGE).splitlines()[0] == "Home About"


def test_link_density_and_the_article_rule():
    blocks = html_blocks(PAGE)
    nav = next(b for b in blocks if b.text == "Home About")
    assert nav.link_density > 0.5 and not nav.in_article
    kept = [b.text for b in drop_boilerplate(blocks, 0.5)]
    assert "Home About" not in kept and "A reference" in kept
    kept = [b.text for b in drop_boilerplate(blocks, 0.5, keep_article_links=False)]
    assert "A reference" not in kept


def test_repeated_blocks_ignore_link_lists():
    pages = [html_blocks(PAGE.replace("A title", f"Title {i}")) for i in range(3)]
    repeated = repeated_blocks(pages, at_least=3)
    assert "All rights reserved." in repeated and "Home About" not in repeated
    assert "Title 0" not in repeated


def test_pdf_columns_read_in_order():
    text = " ".join(f"word{i:04d}" for i in range(1500))
    pdf = make_pdf("A title", text, random.Random(0), columns=2)
    strings = pdf_strings(pdf)
    assert {round(s[1]) for s in strings} >= {50, 310}
    assert word_recall(read_columns(strings), text) == 1.0
    assert pair_recall(read_columns(strings).replace("\n", " "), text) == 1.0
    braided = " ".join(s[3] for s in sorted(strings, key=lambda s: (s[0], -s[2], s[1])))
    assert pair_recall(braided, text) < 0.9


def test_dehyphenate_needs_the_word():
    assert dehyphenate("photo-\nsynthesis and first-\norder", {"photosynthesis"}) == \
        "photosynthesis and first-order"


def test_mojibake_round_trip():
    clean = smarten("It's the \"quoted\" word -- and caf\u00e9, na\u00efve, \u00e0 la.")
    assert repair_mojibake(mojibake(clean)) == clean
    assert repair_mojibake(clean) == clean
    assert repair_mojibake("\u0915\u093e \u0627\u0644") == "\u0915\u093e \u0627\u0644"


def test_strip_invisible_keeps_joiners():
    text = add_invisible("Photosynthesisation of 12 kg and/or more", random.Random(1))
    assert strip_invisible(text) == "Photosynthesisation of 12 kg and/or more"
    assert strip_invisible("a\u200cb\u200dc") == "a\u200cb\u200dc"


def test_scores_and_normalise():
    assert line_scores("a\nb\nb\n", "b\nc") == (1, 3, 2)
    assert normalise("  e\u0301  x \n\n y ") == "\u00e9 x\ny"
    assert word_recall("b a", "a b") == 1.0 and pair_recall("b a", "a b") == 0.0
