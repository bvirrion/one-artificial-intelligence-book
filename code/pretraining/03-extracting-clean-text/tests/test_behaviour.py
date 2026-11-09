"""What the chapter claims about tags, PDFs, encodings and tokens, on small inputs: CI checks this."""
import ast
import random
import time
import unicodedata
from pathlib import Path

from lab.chat import load_tokenizer
from lab.crawl import add_invisible, make_pdf, mojibake, smarten
from lab.extract import pair_recall, pdf_strings, read_columns, repair_mojibake, strip_invisible, word_recall

STEPS = Path(__file__).resolve().parents[1] / "steps"
PAGE = ("<html><head><style>p{color:red}</style></head><body><nav><a href='/'>Home</a></nav>"
        "<!-- note --><p>First sentence.</p><p>Second sentence.</p><footer>Footer</footer></body></html>")


def defs(step, *names):
    """The imports, constants, classes and named functions of a step, without its pipeline."""
    tree = ast.parse((STEPS / step).read_text(encoding="utf8"))
    keep = [n for n in tree.body if isinstance(n, ast.Import | ast.ImportFrom)
            or (isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") in names for t in n.targets))]
    namespace = {"__name__": "steps"}
    exec(compile(ast.Module(keep, []), step, "exec"), namespace)  # noqa: S102
    return namespace


def test_a_regex_keeps_style_and_runs_words_together():
    text = defs("s01_regex.py", "strip_tags")["strip_tags"](PAGE)
    assert "color:red" in text and "HomeFirst" in text


def test_the_parser_loses_the_rest_of_a_page_after_an_open_comment():
    strip = defs("s03_parser.py", "Text", "strip_tags")["strip_tags"]
    assert "Second sentence." in strip(PAGE)
    broken = strip(PAGE.replace("<!-- note -->", "<!-- note ->"))
    assert "Second sentence." not in broken and "color" not in broken


def test_the_watchdog_stops_a_slow_call():
    watchdog = defs("s02_hang.py", "watchdog")["watchdog"]
    start = time.perf_counter()
    assert watchdog(time.sleep, 5, seconds=0.5) is None
    assert time.perf_counter() - start < 4


def test_blocks_become_lines():
    ns = defs("s04_blocks.py", "BLOCKS", "Text", "strip_tags")
    assert ns["strip_tags"](PAGE).splitlines() == ["Home", "First sentence.", "Second sentence.", "Footer"]


def test_braided_columns_keep_words_and_lose_pairs():
    text = " ".join(f"w{i}" for i in range(2000))
    strings = pdf_strings(make_pdf("T", text, random.Random(0)))
    braided = " ".join(s[3] for s in sorted(strings, key=lambda s: (s[0], -s[2], s[1])) if 40 < s[2] < 800)
    assert word_recall(braided, text) == 1.0 and pair_recall(braided, text) < 0.95
    assert pair_recall(read_columns(strings).replace("\n", " "), text) == 1.0


def test_mojibake_is_three_characters_and_one_repair_undoes_it():
    clean = smarten("the model's output")
    assert len(mojibake(clean)) == len(clean) + 2 and repair_mojibake(mojibake(clean)) == clean


def test_nfkc_keeps_soft_hyphens_and_zero_width_spaces():
    text = add_invisible("Photosynthesisation and/or 12 kg", random.Random(1))
    nfkc = unicodedata.normalize("NFKC", text)
    assert "\u00ad" in nfkc and "\u200b" in nfkc and "\u00a0" not in nfkc
    assert strip_invisible(text) == "Photosynthesisation and/or 12 kg"
    assert "\u00a0".split() == []  # str.split treats a no-break space as white space


def test_a_curly_quote_is_three_byte_tokens():
    tok = load_tokenizer()
    assert all(128 <= i < 256 for i in tok.encode("\u2019")) and len(tok.encode("\u2019")) == 3
    assert len(tok.encode("\ufffd")) == len(tok.encode("\u2019"))
