"""Text extraction (Book 6 ch. 3): HTML pages and simple PDFs to text, with the repairs a crawl needs.

Only the standard library. An HTML page becomes a list of blocks, each with its text and how much of it sits inside
links; a filter drops the blocks that look like a template. A PDF becomes positioned strings, read column by column.
Two repairs undo damage that encodings and editors leave in text, and two scores compare an extraction with gold text.
"""
import html as _html
import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser

BLOCK_TAGS = {"address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
              "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p",
              "pre", "section", "table", "td", "th", "tr", "ul"}
SKIP_TAGS = {"script", "style", "head", "noscript", "template", "svg", "button"}
INVISIBLE = {"\u00ad": "", "\u200b": "", "\u2060": "", "\ufeff": "", "\u00a0": " "}  # not U+200C or U+200D


@dataclass
class Block:
    """A run of text between two block boundaries: its words (lines kept in <pre>), link characters, and place."""
    text: str
    tag: str
    link_chars: int
    in_article: bool

    @property
    def link_density(self) -> float:
        return self.link_chars / max(1, len(self.text))


class _Blocks(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks, self.parts, self.links = [], [], 0
        self.skip = self.anchor = self.article = self.pre = 0
        self.tag = "body"

    def flush(self):
        raw = "".join(self.parts)
        if self.pre:  # code keeps its lines and its indentation
            text = "\n".join(line.rstrip() for line in raw.splitlines() if line.strip())
        else:
            text = " ".join(raw.split())
        if text:
            self.blocks.append(Block(text, self.tag, min(self.links, len(text)), self.article > 0))
        self.parts, self.links = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag in BLOCK_TAGS:
            self.flush()
            self.tag = tag
        if tag == "a":
            self.anchor += 1
        if tag == "article":
            self.article += 1
        if tag == "pre":
            self.pre += 1

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
        elif tag in BLOCK_TAGS:
            self.flush()
        if tag == "pre":
            self.pre = max(0, self.pre - 1)
        if tag == "a":
            self.anchor = max(0, self.anchor - 1)
        if tag == "article":
            self.article = max(0, self.article - 1)

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)
            if self.anchor:
                self.links += len(" ".join(data.split()))


def html_blocks(page: str) -> list[Block]:
    """The blocks of an HTML page, in order, with entities decoded and white space collapsed."""
    parser = _Blocks()
    parser.feed(page)
    parser.close()
    parser.flush()
    return parser.blocks


def html_to_text(page: str) -> str:
    """Every block of a page, one per line: the text a browser would show, menus and footers included."""
    return "\n".join(b.text for b in html_blocks(page))


def drop_boilerplate(blocks: list[Block], max_link_density: float = 0.5, repeated: set | None = None,
                     keep_article_links: bool = True) -> list[Block]:
    """Drop link-heavy blocks and blocks in `repeated` (texts a site repeats on many pages).

    A link-heavy block inside <article> is kept when keep_article_links is true: a reference list is content
    when the page says so. (A side bar inside <main> is not: <main> often holds the side bar too.)
    """
    out = []
    for b in blocks:
        if repeated and b.text in repeated:
            continue
        if b.link_density > max_link_density and not (keep_article_links and b.in_article):
            continue
        out.append(b)
    return out


def repeated_blocks(pages: list[list[Block]], at_least: int = 3, max_link_density: float = 0.5) -> set:
    """Texts of blocks that occur on at least `at_least` of the given pages (pass the pages of one site).

    Blocks made mostly of links are not counted: a list of a site's titles would otherwise make every title,
    and so every page's own heading, a repeat.
    """
    seen = Counter(t for blocks in pages for t in {b.text for b in blocks if b.link_density <= max_link_density})
    return {t for t, n in seen.items() if n >= at_least}


# --------------------------------------------------------------------------------------------------- PDF text
_STREAM = re.compile(rb"<<([^>]*?/FlateDecode[^>]*?)>>\s*stream\r?\n(.*?)\r?\nendstream", re.S)
_TEXT = re.compile(r"1 0 0 1 (-?[\d.]+) (-?[\d.]+) Tm\s*(\[.*?\]\s*TJ|\((?:[^()\\]|\\.)*\)\s*Tj)", re.S)
_STRING = re.compile(r"\((?:[^()\\]|\\.)*\)")


def _unescape(s: str) -> str:
    return re.sub(r"\\(.)", r"\1", s[1:-1])


def pdf_strings(pdf: bytes) -> list[tuple[int, float, float, str]]:
    """(page, x, y, text) for every string a simple PDF draws with Tm then Tj or TJ, page by page.

    Pages are taken in the order of their content streams. Kerning numbers inside TJ arrays are dropped; a gap
    wider than 200 thousandths of an em would have been a space, and none of our files has one.
    """
    out = []
    for page, m in enumerate(_STREAM.finditer(pdf)):
        ops = zlib.decompress(m.group(2)).decode("latin-1")
        for x, y, shown in _TEXT.findall(ops):
            text = "".join(_unescape(s) for s in _STRING.findall(shown))
            out.append((page, float(x), float(y), text))
    return out


def read_columns(strings, top: float = 800, bottom: float = 40, gap: float = 100) -> str:
    """The text of each page column by column, top to bottom, without running headers and page numbers.

    Strings above `top` or below `bottom` are dropped. Columns are found per page as clusters of x positions
    separated by more than `gap` points.
    """
    lines = []
    for page in sorted({s[0] for s in strings}):
        body = [s for s in strings if s[0] == page and bottom < s[2] < top]
        xs = sorted({s[1] for s in body})
        starts = [x for i, x in enumerate(xs) if i == 0 or x - xs[i - 1] > gap]
        column = {x: sum(start <= x for start in starts) for x in xs}
        lines += [s[3] for s in sorted(body, key=lambda s: (column[s[1]], -s[2], s[1]))]
    return "\n".join(lines)


def dehyphenate(text: str, vocabulary: set) -> str:
    """Join a word broken by a hyphen at a line end when the joined word is in `vocabulary`; else keep the hyphen."""
    def join(m):
        word = m.group(1) + m.group(2)
        return word if word.lower() in vocabulary else f"{m.group(1)}-{m.group(2)}"
    text = re.sub(r"([A-Za-z]+)-\n([A-Za-z]+)", join, text)
    return text


# ------------------------------------------------------------------------------------------------------ repairs
_CP1252 = {chr(b): b for b in range(256)}
_CP1252.update({bytes([b]).decode("cp1252"): b for b in range(128, 256) if b not in (0x81, 0x8D, 0x8F, 0x90, 0x9D)})
_TAIL = re.escape("".join(c for c, b in _CP1252.items() if 0x80 <= b <= 0xBF))  # how a continuation byte reads
_MOJI = re.compile("[\u00c2-\u00f4][" + _TAIL + "]{1,3}")


def _undo(m: re.Match) -> str:
    s = m.group(0)
    try:
        return bytes(_CP1252[c] for c in s).decode("utf8")
    except (KeyError, UnicodeDecodeError):
        return s


def repair_mojibake(text: str) -> str:
    """Undo UTF-8 read as Windows-1252: each run that is the cp1252 spelling of a valid UTF-8 sequence is decoded."""
    return _MOJI.sub(_undo, text)


def strip_invisible(text: str) -> str:
    """Remove soft hyphens, zero-width spaces, word joiners and byte-order marks; no-break spaces become spaces.

    Zero-width joiners and non-joiners (U+200C, U+200D) stay: Persian, Hindi and emoji need them.
    """
    return "".join(INVISIBLE.get(c, c) for c in text)


def normalise(text: str) -> str:
    """NFC, then white space collapsed within each line, empty lines dropped."""
    lines = (" ".join(line.split()) for line in unicodedata.normalize("NFC", text).splitlines())
    return "\n".join(line for line in lines if line)


# ------------------------------------------------------------------------------------------------------- scores
def line_scores(extracted: str, gold: str) -> tuple[int, int, int]:
    """(matched, extracted, gold): non-empty lines compared as multisets, after white space is collapsed."""
    e = Counter(" ".join(u.split()) for u in extracted.splitlines() if u.strip())
    g = Counter(" ".join(u.split()) for u in gold.splitlines() if u.strip())
    return sum((e & g).values()), sum(e.values()), sum(g.values())


def pair_recall(extracted: str, gold: str) -> float:
    """The share of the gold text's adjacent word pairs that also appear, as pairs, in the extraction."""
    def pairs(t):
        w = t.split()
        return Counter(zip(w, w[1:], strict=False))
    g = pairs(gold)
    return sum((pairs(extracted) & g).values()) / max(1, sum(g.values()))


def word_recall(extracted: str, gold: str) -> float:
    """The share of the gold text's words that appear in the extraction, counted as multisets."""
    g = Counter(gold.split())
    return sum((Counter(extracted.split()) & g).values()) / max(1, sum(g.values()))


def unescape(text: str) -> str:
    """HTML entities decoded, for text that did not go through the parser."""
    return _html.unescape(text)
