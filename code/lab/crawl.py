"""A generated web crawl (Book 6, Part I). Every page is made from this series' own text; every fault is planted.

No byte of it comes from the web. make_mini_crawl(seed, pages) writes `crawl.warc.gz` and `truth.jsonl` into
.lab-cache/: WARC records of HTML pages, PDFs and robots.txt files on reserved example hosts (RFC 2606 and RFC 6761),
built from lab.corpus (train documents of the base corpus, the parallel language paragraphs and the code sample) and
wrapped in site templates. The truth file says, for each record, what the generator put there: the gold text, the
true language and the header's, the kind of junk, the original of each duplicate, the licence that applies, the
synthetic personal records, the quiz items and the canary. So every filter of Part I gets an exact precision and
recall, and the numbers are those of synthetic data, which print says.

Frozen once Book 6 ch. 1 captured its outputs: every output of Part I depends on these bytes. Add, never change: a
new behaviour goes in a new function or a new module.
"""
import gzip
import hashlib
import html
import json
import os
import random
import re
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from lab.corpus import LANGUAGES, load_documents, load_language, load_text
from lab.runcache import cache_dir

AGENT = "lab-crawler"  # the user agent our crawl announces
OTHER_AGENT = "ExampleAIBot"  # an invented AI crawler that some robots files name
CANARY = "LAB EVAL DATA: DO NOT TRAIN ON THIS PAGE. canary " + hashlib.sha256(b"one-ai-book-6-canary").hexdigest()[:32]
SUBJECTS = ["math", "physics", "biology", "chemistry", "earth", "quant"]

GIVEN = ["Amara", "Bastien", "Chiara", "Dmitri", "Elif", "Farid", "Greta", "Hiroshi", "Ines", "Jonas", "Kavya",
         "Lucas", "Maren", "Nadia", "Oskar", "Priya", "Quentin", "Rosa", "Samir", "Tove", "Ugo", "Vera", "Wen",
         "Ximena", "Yusuf", "Zofia", "Anil", "Brigid", "Cyrus", "Dalia", "Emeka", "Fleur", "Goran", "Hana"]
SYLL = ["vel", "mor", "an", "dri", "ka", "lo", "ther", "quin", "sa", "bel", "tor", "ven", "ri", "ola", "mund", "zar",
        "pel", "ast", "cor", "nie", "ul", "brek", "fen", "gar", "hol", "isk", "jor", "lun", "mav", "nor"]
ROLES = ["editor", "lab manager", "teacher", "librarian", "technician", "coordinator", "volunteer", "web admin"]
ADJ = ["quiet", "bright", "open", "little", "northern", "clear", "green", "steady", "curious", "silver", "plain",
       "daily", "deep", "first", "simple", "careful", "patient", "golden", "humble", "wide"]
NOUN = ["harbor", "atlas", "lantern", "notes", "orchard", "compass", "garden", "ledger", "workshop", "bench",
        "field", "library", "almanac", "bridge", "circle", "studio", "quarry", "meadow", "signal", "beacon"]
NAV = ["Home", "About", "Courses", "Blog", "Contact", "Archive", "Topics", "Resources", "Events", "Shop", "Help",
       "Login", "Search", "News", "Newsletter", "Team", "Donate", "FAQ"]
PRODUCTS = ["garden chairs", "phone cases", "running shoes", "desk lamps", "water bottles", "bike lights",
            "wall clocks", "tea towels", "rain jackets", "plant pots", "travel mugs", "door mats"]
TOWNS = ["Northfield", "Easton", "Westbrook", "Southport", "Millbay", "Ashford", "Redwater", "Highcliff"]
LOREM = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor incididunt ut labore et "
         "dolore magna aliqua enim ad minim veniam quis nostrud exercitation ullamco laboris nisi aliquip ex ea "
         "commodo consequat duis aute irure in reprehenderit voluptate velit esse cillum fugiat nulla pariatur").split()
LICENCES = {"CC BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
            "CC BY-SA 4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
            "CC BY-NC-SA 4.0": "https://creativecommons.org/licenses/by-nc-sa/4.0/"}
COOKIE = ["We use cookies to improve your experience. By continuing to browse you accept our use of cookies. "
          "Accept | Settings",
          "This site uses cookies for analytics and to remember your preferences. Read our cookie policy. OK",
          "Cookies help us deliver our services. By using our services, you agree to our use of cookies. Learn more"]
NEWSLETTER = "Subscribe to our newsletter: one e-mail a month, no spam. Enter your address and press Subscribe."
MENTION = ("Many sites put their text under a Creative Commons licence, which lets others reuse it on stated "
           "conditions. Whether a given page is licensed that way is a separate question.")
CSS = ["body{margin:0;font-family:sans-serif;color:#222}", ".nav li{display:inline-block;padding:4px 8px}",
       "footer{font-size:12px;color:#666;border-top:1px solid #ddd}", ".cookie{position:fixed;bottom:0;width:100%}",
       "article p{line-height:1.5;max-width:42em}", "@media (max-width:600px){.side{display:none}}"]
JS = ["window.dataLayer=window.dataLayer||[];function track(e){dataLayer.push({event:e,t:Date.now()})}",
      "document.addEventListener('DOMContentLoaded',function(){var b=document.querySelector('.cookie button');"
      "if(b){b.onclick=function(){document.cookie='ok=1;path=/';b.parentNode.remove()}}})",
      "var q=location.search.match(/session=([a-z0-9]+)/);if(q){sessionStorage.setItem('s',q[1])}",
      "var n=document.links.length;for(var i=0;i<n;i++){if(document.links[i].host!==location.host){"
      "document.links[i].rel='noopener'}}"]


@dataclass
class Record:
    """One WARC record: its WARC headers, and for a response its HTTP status, headers and body bytes."""
    warc: dict
    status: int = 0
    http: dict = field(default_factory=dict)
    body: bytes = b""

    @property
    def url(self) -> str:
        return self.warc.get("WARC-Target-URI", "")


# ----------------------------------------------------------------------------------------------- reading a WARC file
def parse_record(raw: bytes) -> Record:
    """A WARC record from the bytes of one gzip member. ValueError if its block is shorter than Content-Length."""
    head, _, rest = raw.partition(b"\r\n\r\n")
    lines = head.decode("utf8").split("\r\n")
    if not lines[0].startswith("WARC/"):
        raise ValueError(f"not a WARC record: {lines[0][:40]!r}")
    warc = dict(line.split(": ", 1) for line in lines[1:])
    n = int(warc["Content-Length"])
    if len(rest) < n:
        raise ValueError(f"truncated record: {len(rest)} of {n} bytes")
    block = rest[:n]
    if not warc.get("Content-Type", "").startswith("application/http"):
        return Record(warc, body=block)
    hhead, _, body = block.partition(b"\r\n\r\n")
    hl = hhead.decode("latin-1").split("\r\n")
    status = int(hl[0].split()[1])
    http = dict(line.split(": ", 1) for line in hl[1:])
    return Record(warc, status, http, body)


def iter_warc(path, problems: list | None = None) -> Iterator[Record]:
    """Every record of a .warc.gz file with one gzip member per record, as crawlers write them.

    A member that is cut short or does not parse raises, unless `problems` is a list: then (offset, reason) is
    appended to it and reading goes on with the next member.
    """
    data = Path(path).read_bytes()
    at = 0
    while at < len(data):
        d = zlib.decompressobj(31)
        try:
            raw = d.decompress(data[at:])
            if not d.eof:
                raise ValueError("gzip member cut short")
            record = parse_record(raw)
        except (ValueError, zlib.error) as e:
            if problems is None:
                raise
            problems.append((at, str(e)))
            return
        yield record
        at = len(data) - len(d.unused_data)


# ------------------------------------------------------------------------------------------ robots exclusion (RFC 9309)
def robots_groups(text: str) -> list[tuple[list[str], list[tuple[str, str]]]]:
    """The groups of a robots.txt file: ([user agents], [(allow|disallow, path pattern)])."""
    groups, agents, rules, last = [], [], [], None
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        key, value = (s.strip() for s in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if last == "rule":
                groups.append((agents, rules))
                agents, rules = [], []
            agents.append(value.lower())
            last = "agent"
        elif key in ("allow", "disallow"):
            rules.append((key, value))
            last = "rule"
    if agents:
        groups.append((agents, rules))
    return groups


def _pattern(path: str) -> re.Pattern:
    body = re.escape(path).replace(r"\*", ".*")
    if body.endswith(r"\$"):
        body = body[:-2] + "$"
    return re.compile(body)


def allowed(robots: str, agent: str, url: str) -> bool:
    """RFC 9309: the group naming the agent (else '*'); the longest matching rule wins; allow wins a tie."""
    path = "/" + url.split("://", 1)[-1].split("/", 1)[-1] if "://" in url else url
    groups = robots_groups(robots)
    mine = [r for a, r in groups if agent.lower() in a]
    rules = [rule for g in mine for rule in g] if mine else [rule for a, r in groups if "*" in a for rule in r]
    best = None
    for kind, pat in rules:
        if not pat:
            continue
        if _pattern(pat).match(path):
            key = (len(pat), kind == "allow")
            if best is None or key > best[0]:
                best = (key, kind)
    return best is None or best[1] == "allow"


# ------------------------------------------------------------------------------------------------------ a small PDF
def _pdf_lines(text: str, width: int, rng: random.Random) -> list[str]:
    """Wrap text into lines of at most `width` characters, splitting long words with a hyphen."""
    lines, line = [], ""
    for word in text.split():
        room = width - len(line) - (1 if line else 0)
        if len(word) <= room:
            line = f"{line} {word}" if line else word
            continue
        if room >= 5 and len(word) >= 8 and word.isalpha():
            cut = min(room - 1, len(word) - 3)
            lines.append(f"{line} {word[:cut]}-" if line else f"{word[:cut]}-")
            line = word[cut:]
            continue
        lines.append(line)
        line = word
    if line:
        lines.append(line)
    return lines


def _pdf_string(s: str) -> str:
    return "(" + s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ")"


def make_pdf(title: str, text: str, rng: random.Random, columns: int = 2) -> bytes:
    """A real PDF 1.4 of `text` in `columns` columns, Helvetica 9 pt, a running header and page numbers.

    Every line is placed by its own text matrix, column by column, as many producers draw them. Some lines are
    written as TJ arrays with small kerning numbers. The content streams are Flate-compressed.
    """
    width = 52 if columns == 2 else 105
    lines = _pdf_lines(text, width, rng)
    xs = [50, 310] if columns == 2 else [50]
    per_col, pages, i = 62, [], 0
    while i < len(lines):
        ops = [f"BT /F1 8 Tf 1 0 0 1 50 810 Tm {_pdf_string(title[:60])} Tj ET"]
        for x in xs:
            y = 780
            for line in lines[i:i + per_col]:
                if rng.random() < 0.3 and len(line) > 12:
                    k = rng.randrange(3, len(line) - 3)
                    shown = f"[{_pdf_string(line[:k])} -{rng.randrange(10, 40)} {_pdf_string(line[k:])}] TJ"
                else:
                    shown = f"{_pdf_string(line)} Tj"
                ops.append(f"BT /F1 9 Tf 1 0 0 1 {x} {y} Tm {shown} ET")
                y -= 11
            i += per_col
        ops.append(f"BT /F1 8 Tf 1 0 0 1 290 30 Tm ({len(pages) + 1}) Tj ET")
        pages.append(zlib.compress("\n".join(ops).encode("latin-1"), 6))
    n = len(pages)
    objs = ["<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [" + " ".join(f"{4 + 2 * k} 0 R" for k in range(n)) + f"] /Count {n} >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for k, stream in enumerate(pages):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {5 + 2 * k} 0 R >>")
        objs.append(stream)
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for k, obj in enumerate(objs, 1):
        offsets.append(len(out))
        if isinstance(obj, bytes):
            out += f"{k} 0 obj\n<< /Length {len(obj)} /Filter /FlateDecode >>\nstream\n".encode() + obj
            out += b"\nendstream\nendobj\n"
        else:
            out += f"{k} 0 obj\n{obj}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


# ------------------------------------------------------------------------------------------------- text and damage
def _chunks(text: str, rng: random.Random, low: int, high: int) -> list[str]:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    out, cur, target = [], [], rng.randint(low, high)
    for p in paras:
        cur.append(p)
        if sum(len(c) for c in cur) >= target:
            out.append("\n\n".join(cur))
            cur, target = [], rng.randint(low, high)
    if cur and sum(len(c) for c in cur) >= low // 2:
        out.append("\n\n".join(cur))
    return out


def smarten(text: str) -> str:
    """Typographic quotes and dashes, as an editor or a CMS would put them."""
    text = re.sub(r"(?<=[A-Za-z])'(?=[A-Za-z])", "\u2019", text)
    text = re.sub(r'"([^"\n]{1,200})"', "\u201c\\1\u201d", text)
    return text.replace(" -- ", " \u2013 ")


def _sloppy_cp1252(b: bytes) -> str:
    out = []
    for byte in b:
        try:
            out.append(bytes([byte]).decode("cp1252"))
        except UnicodeDecodeError:
            out.append(chr(byte))
    return "".join(out)


def mojibake(text: str) -> str:
    """UTF-8 bytes read as Windows-1252 once too often: an apostrophe becomes three characters."""
    return "".join(_sloppy_cp1252(ch.encode("utf8")) if ord(ch) > 127 else ch for ch in text)


def add_invisible(text: str, rng: random.Random) -> str:
    """Soft hyphens in long words, no-break spaces before units, zero-width spaces after slashes."""
    def soft(m):
        w = m.group(0)
        k = rng.randrange(3, len(w) - 3)
        return w[:k] + "\u00ad" + w[k:]
    text = re.sub(r"[A-Za-z]{11,}", lambda m: soft(m) if rng.random() < 0.5 else m.group(0), text)
    text = re.sub(r"(?<=\d) (?=(?:kg|km|cm|mm|nm|ms|mol|Hz|K|J|W|V|m|s|g)\b)", "\u00a0", text)
    return text.replace("/", "/\u200b")


def _word_edit(text: str, rng: random.Random, n: int) -> str:
    words = text.split(" ")
    for _ in range(n):
        k = rng.randrange(len(words))
        if words[k].isalpha() and len(words[k]) > 3:
            words[k] = rng.choice(["new", "other", "small", "large", "early", "late", "simple", "main", "same"])
    return " ".join(words)


# --------------------------------------------------------------------------------------------- the generator itself
def _name(rng: random.Random) -> tuple[str, str]:
    return rng.choice(GIVEN), "".join(rng.choice(SYLL) for _ in range(rng.choice((2, 3)))).capitalize()


def _phone(rng: random.Random) -> str:
    # 555-0100 to 555-0199 are set aside for fiction in the North American numbering plan.
    area, line = rng.choice((206, 312, 415, 512, 617, 720, 919)), rng.randrange(100, 200)
    return rng.choice((f"+1 ({area}) 555-0{line}", f"{area}-555-0{line}", f"+1 {area} 555 0{line}"))


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch) * (2 if i % 2 else 1)
        total += d - 9 if d > 9 else d
    return total % 10 == 0


def _card(rng: random.Random, valid: bool) -> str:
    body = "0000" + "".join(str(rng.randrange(10)) for _ in range(11))
    for last in "0123456789":
        if luhn_ok(body + last) == valid:
            return " ".join((body + last)[i:i + 4] for i in range(0, 16, 4))
    raise AssertionError


def quiz_item(rng: random.Random) -> tuple[str, str]:
    """One short question and its answer, from a few templates."""
    kind = rng.randrange(3)
    if kind == 0:
        a, b = rng.randrange(10, 100), rng.randrange(10, 100)
        return f"What is {a} + {b}?", str(a + b)
    if kind == 1:
        kg = rng.randrange(2, 40) / 2
        return f"How many grams are there in {kg:g} kilograms?", f"{int(kg * 1000)}"
    a, b = rng.randrange(3, 13), rng.randrange(3, 13)
    return f"A rectangle is {a} cm by {b} cm. What is its area in square centimetres?", str(a * b)


class _Site:
    def __init__(self, rng: random.Random, kind: str, n: int, tld: str):
        self.kind, self.rng = kind, rng
        a, b = rng.choice(ADJ), rng.choice(NOUN)
        self.title = f"{a.capitalize()} {b.capitalize()}"
        self.host = f"{'www.' if rng.random() < 0.4 else ''}{a}-{b}-{n}.{tld}"
        self.semantic = rng.random() < 0.5
        self.nav = rng.sample(NAV, rng.randint(4, 9))
        self.cookie = rng.choice(COOKIE) if rng.random() < 0.6 else None
        self.newsletter = rng.random() < 0.35
        self.side = rng.random() < 0.5
        self.css = rng.sample(CSS, rng.randint(2, 5))
        self.js = rng.sample(JS, rng.randint(1, 3))
        self.lang = "en"
        self.header_lang = "en" if rng.random() < 0.8 else None
        r = rng.random()
        self.licence = (rng.choice(list(LICENCES)) if r < 0.45 else "all rights reserved" if r < 0.75 else None)
        self.licence_tag = self.licence in LICENCES and rng.random() < 0.6
        self.licence_footer = self.licence is not None and (not self.licence_tag or rng.random() < 0.5)
        self.conflict = self.licence_tag and rng.random() < 0.1  # tag says CC, footer says all rights reserved
        self.tdm = rng.random() < 0.08
        self.smart = rng.random() < 0.4
        self.broken = self.smart and rng.random() < 0.25  # mojibake on every page
        self.invisible = rng.random() < 0.12
        self.charset_lie = (not self.broken) and self.smart and rng.random() < 0.08  # cp1252 bytes, says utf-8
        self.author_box = rng.random() < 0.15
        self.comments = rng.random() < 0.3  # HTML comments, one with a tag inside
        self.inline_links = rng.random() < 0.3
        self.refs = rng.random() < 0.15  # a list of links that is content
        r = rng.random()
        self.robots_kind = ("open" if r < 0.55 else "private" if r < 0.72 else "optout" if r < 0.85
                            else "pattern" if r < 0.95 else "agent")
        self.pages: list[str] = []

    def robots(self) -> str:
        k = self.robots_kind
        if k == "open":
            return "User-agent: *\nDisallow:\n"
        if k == "private":
            return "User-agent: *\nDisallow: /private/\nAllow: /private/notice.html\n"
        if k == "optout":
            return f"User-agent: {AGENT}\nUser-agent: {OTHER_AGENT}\nDisallow: /\n\nUser-agent: *\nAllow: /\n"
        if k == "pattern":
            return "User-agent: *\nDisallow: /*?session=\nDisallow: /*.pdf$\n"
        return f"User-agent: {OTHER_AGENT}\nDisallow: /\n\nUser-agent: *\nDisallow: /drafts/\n"

    def page(self, title: str, body_html: str, extra_head: str = "", footer_extra: str = "") -> str:
        r = self.rng
        head = [f"<meta charset=\"utf-8\"><title>{html.escape(title)} | {self.title}</title>",
                "<style>" + "".join(self.css) + "</style>"]
        head += [f"<script>{j}</script>" for j in self.js[:1]]
        if self.licence_tag:
            lic = "CC BY 4.0" if self.conflict else self.licence
            head.append(f"<link rel=\"license\" href=\"{LICENCES[lic]}\">")
        if self.tdm:
            head.append("<meta name=\"tdm-reservation\" content=\"1\">")
        head.append(extra_head)
        nav = "".join(f"<li><a href=\"/{n.lower()}/\">{n}</a></li>" for n in self.nav)
        nav = (f"<nav class=\"nav\"><ul>{nav}</ul></nav>" if self.semantic
               else f"<div class=\"menu\"><ul>{nav}</ul></div>")
        cookie = f"<div class=\"cookie\">{html.escape(self.cookie)} <button>OK</button></div>" if self.cookie else ""
        side = ""
        if self.side and self.pages:
            links = "".join(f"<li><a href=\"{u}\">{html.escape(t)}</a></li>" for u, t in
                            r.sample(self.pages, min(5, len(self.pages))))
            side = (f"<aside class=\"side\"><h3>Related posts</h3><ul>{links}</ul></aside>" if self.semantic
                    else f"<div class=\"side\"><b>Related posts</b><ul>{links}</ul></div>")
        news = f"<div class=\"newsletter\"><p>{NEWSLETTER}</p><form><input><button>Subscribe</button></form></div>" \
            if self.newsletter else ""
        foot = [f"&copy; 2026 {self.title}."]
        if self.licence_footer or self.conflict:
            if self.conflict or self.licence == "all rights reserved":
                foot.append("All rights reserved.")
            else:
                foot.append(f"Text on this site is available under {self.licence}.")
        foot.append("Privacy | Terms | Contact")
        foot = f"<footer><p>{' '.join(foot)}</p>{footer_extra}</footer>" if self.semantic else \
            f"<div class=\"footer\"><p>{' '.join(foot)}</p>{footer_extra}</div>"
        if self.comments:
            body_html = "<!-- main content starts here -->" + body_html
            foot = foot + "<!-- tracking pixel: <img src=\"/px.gif\" alt=\"\"> removed 2026-02 -->"
        main = (f"<main><article><h1>{html.escape(title)}</h1>{body_html}</article>{side}</main>" if self.semantic
                else f"<div class=\"content\"><h1>{html.escape(title)}</h1>{body_html}</div>{side}")
        lang = f" lang=\"{self.header_lang}\"" if self.header_lang else ""
        scripts = "".join(f"<script>{j}</script>" for j in self.js[1:])
        return (f"<!DOCTYPE html><html{lang}><head>{''.join(head)}</head><body>{cookie}{nav}{main}{news}{foot}"
                f"{scripts}</body></html>")


def _paras_html(text: str, entities: bool, links: random.Random | None = None) -> str:
    out = []
    for p in text.split("\n\n"):
        e = html.escape(p, quote=False)
        if entities:
            e = e.replace("\u2019", "&#8217;").replace("\u00a0", "&nbsp;")
        if links is not None:
            words = re.findall(r"(?<= )[a-z]{6,}(?= )", e)
            for w in links.sample(words, min(len(words), links.randint(0, 2))):
                e = e.replace(f" {w} ", f" <a href=\"/topics/{w}/\">{w}</a> ", 1)
        out.append(f"<p>{e}</p>")
    return "".join(out)


RATES = {"subject": 0.52, "lang": 0.09, "code": 0.04, "pdf": 0.012, "quiz": 0.015, "directory": 0.01,
         "spam": 0.025, "listing": 0.02, "linkfarm": 0.02, "gibberish": 0.015, "lorem": 0.015, "salad": 0.025,
         "parked": 0.01, "navonly": 0.015, "notfound": 0.01, "redirect": 0.01, "exact": 0.045, "session": 0.01,
         "normalised": 0.015, "near": 0.045, "chain": 0.005, "tag": 0.015}
JUNK = ("spam", "listing", "linkfarm", "gibberish", "lorem", "salad", "parked")


def _rates(seed: int) -> dict:
    if seed == 0:
        return dict(RATES)
    rng = random.Random(f"rates-{seed}")
    r = {k: v * rng.uniform(0.6, 1.5) for k, v in RATES.items()}
    total = sum(r.values())
    return {k: v / total for k, v in r.items()}


def _junk_text(kind: str, rng: random.Random, pool: list[str]) -> str:
    if kind == "spam":
        p, t = rng.choice(PRODUCTS), rng.choice(TOWNS)
        lines = [f"Best {p} deals in {t}. Buy {p} online, cheap {p} price, free shipping, {p} sale today.",
                 f"Top 10 {p} {t} 2026. {p.capitalize()} near me. Order {p} now and save big on {p}.",
                 f"Looking for {p}? We have the best {p} at the lowest price. {p.capitalize()} {p} {p}."]
        return "\n\n".join(rng.choice(lines) for _ in range(rng.randint(6, 20)))
    if kind == "listing":
        rows = [f"SKU-{rng.randrange(10000, 99999)} | {rng.choice(PRODUCTS).capitalize()}, {rng.choice(ADJ)} | "
                f"{rng.randrange(3, 90)}.{rng.randrange(10, 99)} | {rng.choice(['In stock', 'Sold out', '2-3 days'])}"
                for _ in range(rng.randint(20, 60))]
        return "\n".join(rows)
    if kind == "gibberish":
        def word():
            return "".join(rng.choice(SYLL) for _ in range(rng.randint(1, 3)))
        sents = [" ".join(word() for _ in range(rng.randint(6, 14))).capitalize() + "."
                 for _ in range(rng.randint(10, 40))]
        return " ".join(sents)
    if kind == "lorem":
        sents = [" ".join(rng.choice(LOREM) for _ in range(rng.randint(8, 16))).capitalize() + "."
                 for _ in range(rng.randint(10, 40))]
        return " ".join(sents)
    if kind == "salad":
        words = rng.choice(pool).split()
        rng.shuffle(words)
        return " ".join(words)
    if kind == "parked":
        return f"This domain is for sale. Make an offer today. Related searches: {', '.join(rng.sample(PRODUCTS, 4))}."
    raise ValueError(kind)


def _generate(seed: int, pages: int):
    rng = random.Random(seed)
    rates = _rates(seed)
    counts = {k: max(1, round(v * pages)) for k, v in rates.items()}
    counts["subject"] += pages - sum(counts.values())
    docs = load_documents("base", "train")
    by_subject = {s: [] for s in SUBJECTS}
    for domain, doc_id, text in docs:
        for c in _chunks(text, rng, 600, 3600):
            by_subject[domain].append((doc_id, c))
    for s in SUBJECTS:
        rng.shuffle(by_subject[s])
    lang_chunks = {lang: _chunks(load_language(lang), random.Random(f"{seed}-{lang}"), 900, 2600)
                   for lang in LANGUAGES}
    code_chunks = _chunks(load_text("code"), rng, 800, 3000)
    rng.shuffle(code_chunks)

    sites, n = [], 0
    tlds = ["example", "test", "example", "example"]

    def new_site(kind):
        nonlocal n
        n += 1
        s = _Site(random.Random(f"{seed}-site-{n}"), kind, n, tlds[n % 4])
        sites.append(s)
        return s

    out = []  # (url, status, http headers, body bytes, truth)
    seen: set[str] = set()

    def unique(url):
        base, k = url, 1
        while url in seen:
            k += 1
            url = f"{base}{'&' if '?' in base else '?'}v={k}"
        seen.add(url)
        return url

    def emit(site, path, title, gold, kind, body_html=None, refs=None, **truth):
        url = unique(f"https://{site.host}{path}")
        text = gold
        if site.smart and kind == "content":
            text = smarten(text)
        page_gold = text
        if site.invisible and kind == "content":
            text = add_invisible(text, random.Random(url))
        if site.broken and kind == "content":
            text = mojibake(text)
        if body_html is None:
            body_html = _paras_html(text, entities=site.semantic and site.smart,
                                    links=random.Random(url) if site.inline_links and kind == "content" else None)
            if refs:
                page_gold += "\n\nFurther reading\n\n" + "\n\n".join(t for _, t in refs)
                body_html += "<h2>Further reading</h2><ul>" + "".join(
                    f"<li><a href=\"{u}\">{html.escape(t)}</a></li>" for u, t in refs) + "</ul>"
        doc = site.page(title, body_html, footer_extra="")
        charset = "utf-8"
        if site.charset_lie and kind == "content":
            body = doc.encode("cp1252", errors="replace")
        else:
            body = doc.encode("utf8")
        headers = {"Content-Type": f"text/html; charset={charset}"}
        if site.header_lang:
            headers["Content-Language"] = site.header_lang
        t = dict(url=url, host=site.host, site_kind=site.kind, kind=kind, lang=truth.pop("lang", site.lang),
                 header_lang=site.header_lang, licence=None if site.conflict else site.licence,
                 licence_tag=site.licence_tag, licence_conflict=site.conflict,
                 licence_mention=False, tdm_reserved=site.tdm, smart=site.smart,
                 mojibake=site.broken and kind == "content",
                 invisible=site.invisible and kind == "content", charset_lie=site.charset_lie and kind == "content",
                 robots_ok=None, gold=page_gold, status=200)
        t.update(truth)
        site.pages.append((path, title))
        out.append([url, 200, headers, body, t])
        return t

    def title_of(text):
        words = re.sub(r"[^A-Za-z ]", " ", text).split()[:6]
        return " ".join(words).capitalize() or "Untitled"

    # Subject sites: our own books as web pages.
    pool_all = []
    for s in SUBJECTS:
        pool_all += [c for _, c in by_subject[s][:50]]
    subject_left = counts["subject"]
    weights = {s: len(by_subject[s]) for s in SUBJECTS}
    total_w = sum(weights.values())
    taken = dict.fromkeys(SUBJECTS, 0)
    for s in SUBJECTS:
        want = round(counts["subject"] * weights[s] / total_w) if s != SUBJECTS[-1] else subject_left
        subject_left -= want
        while want > 0:
            site = new_site("subject")
            k = min(want, rng.randint(4, 30))
            for _ in range(k):
                if taken[s] >= len(by_subject[s]):
                    raise ValueError(f"{pages} pages need more {s} text than the corpus has")
                doc_id, chunk = by_subject[s][taken[s]]
                taken[s] += 1
                gold = chunk
                records = []
                if site.author_box:
                    g, f = _name(site.rng)
                    email = f"{g.lower()}.{f.lower()}@{site.host.removeprefix('www.')}"
                    gold = gold + f"\n\nAbout the author: {g} {f} writes about {s}. Contact: {email}"
                    records += [dict(kind="name", value=f"{g} {f}"), dict(kind="email", value=email)]
                    if site.rng.random() < 0.3:
                        ph = _phone(site.rng)
                        gold += f" or {ph}"
                        records.append(dict(kind="phone", value=ph))
                mention = site.rng.random() < 0.04
                if mention:
                    gold = gold + "\n\n" + MENTION
                path = f"/{s}/{doc_id.split('/')[-1].lower()}-{taken[s]}.html"
                if site.robots_kind == "private" and site.rng.random() < 0.2:
                    path = "/private" + path
                if site.robots_kind == "agent" and site.rng.random() < 0.2:
                    path = "/drafts" + path
                refs = site.rng.sample(site.pages, min(len(site.pages), site.rng.randint(2, 5))) \
                    if site.refs and len(site.pages) >= 2 else None
                emit(site, path, title_of(chunk), gold, "content", domain=s, doc_id=doc_id, records=records,
                     licence_mention=mention, refs=refs, references=bool(refs))
            want -= k

    # Pages in seven other languages (and English), from the parallel paragraphs.
    per_lang = max(1, counts["lang"] // len(LANGUAGES))
    for lang in LANGUAGES:
        chunks = lang_chunks[lang]
        order = list(range(len(chunks)))
        random.Random(f"{seed}-{lang}-order").shuffle(order)
        if per_lang > len(order):
            raise ValueError(f"{pages} pages need more {lang} text than the corpus has")
        left = per_lang
        while left > 0:
            site = new_site("lang")
            site.lang = lang
            site.header_lang = lang if site.rng.random() < 0.7 else "en"
            site.smart = site.broken = site.charset_lie = site.author_box = False
            k = min(left, site.rng.randint(5, 20))
            for _ in range(k):
                i = order.pop()
                emit(site, f"/{lang}/page-{i}.html", f"Page {i}", chunks[i], "content", domain="physics-biology",
                     lang=lang, records=[], chunk=i)
            left -= k

    # Code pages.
    left, ci = counts["code"], 0
    while left > 0:
        site = new_site("code")
        site.smart = site.broken = site.charset_lie = site.invisible = False
        k = min(left, site.rng.randint(5, 25))
        for _ in range(k):
            code = code_chunks[ci % len(code_chunks)]
            ci += 1
            body = f"<p>Here is the listing for this post.</p><pre><code>{html.escape(code, quote=False)}</code></pre>"
            emit(site, f"/code/snippet-{ci}.html", f"Snippet {ci}", code, "content", body_html=body, domain="code",
                 records=[])
        left -= k

    # Quiz pages: questions with answers, some with a canary line.
    left, qi = counts["quiz"], 0
    while left > 0:
        site = new_site("quiz")
        site.smart = site.broken = site.charset_lie = site.invisible = False
        k = min(left, site.rng.randint(5, 15))
        for _ in range(k):
            items = [quiz_item(site.rng) for _ in range(site.rng.randint(8, 20))]
            canary = site.rng.random() < 0.5
            text = "\n\n".join(f"Q: {q} A: {a}" for q, a in items) + (f"\n\n{CANARY}" if canary else "")
            qi += 1
            emit(site, f"/quiz/set-{qi}.html", f"Practice set {qi}", text, "quiz", domain="quiz", records=[],
                 quiz=items, canary=canary)
        left -= k

    # Directory pages: invented people at reserved hosts.
    left = counts["directory"]
    while left > 0:
        site = new_site("directory")
        site.smart = site.broken = site.charset_lie = site.invisible = False
        k = min(left, site.rng.randint(2, 6))
        for j in range(k):
            lines, records = [], []
            for _ in range(site.rng.randint(8, 25)):
                g, f = _name(site.rng)
                email = f"{g[0].lower()}.{f.lower()}@{site.host.removeprefix('www.')}"
                ph = _phone(site.rng)
                lines.append(f"{g} {f}, {site.rng.choice(ROLES)}. E-mail: {email}. Phone: {ph}.")
                records += [dict(kind="name", value=f"{g} {f}"), dict(kind="email", value=email),
                            dict(kind="phone", value=ph)]
            emit(site, f"/team/list-{j}.html", "Our team", "\n\n".join(lines), "directory", domain="directory",
                 records=records)
        left -= k

    # Junk.
    for kind in JUNK:
        left = counts[kind]
        while left > 0:
            site = new_site("junk")
            site.smart = site.broken = site.charset_lie = site.invisible = False
            k = min(left, site.rng.randint(3, 20))
            for j in range(k):
                records = []
                if kind == "linkfarm":
                    anchors = [f"{site.rng.choice(PRODUCTS)} {site.rng.choice(TOWNS)}" for _ in range(80)]
                    body = "<ul>" + "".join(f"<li><a href=\"/go/{i}\">{a}</a></li>"
                                            for i, a in enumerate(anchors)) + "</ul>"
                    text = "\n".join(anchors)
                    emit(site, f"/links/{j}.html", "Useful links", text, "junk", body_html=body, junk=kind,
                         domain="junk", records=records)
                    continue
                text = _junk_text(kind, site.rng, pool_all)
                if kind == "listing":
                    for _ in range(site.rng.randint(1, 3)):
                        valid = site.rng.random() < 0.5
                        card = _card(site.rng, valid)
                        text += f"\nOrder reference {card}"
                        records.append(dict(kind="card" if valid else "card_invalid", value=card))
                    body = "<pre>" + html.escape(text, quote=False) + "</pre>"
                    emit(site, f"/shop/{j}.html", "Products", text, "junk", body_html=body, junk=kind, domain="junk",
                         records=records)
                    continue
                emit(site, f"/p/{j}.html", title_of(text), text, "junk", junk=kind, domain="junk", records=records)
            left -= k

    # Pages with a template and no content; 404s; redirects; tag pages.
    for kind in ("navonly", "notfound", "tag"):
        left = counts[kind]
        while left > 0:
            site = rng.choice([s for s in sites if s.kind == "subject"])
            k = min(left, 3)
            for j in range(k):
                if kind == "navonly":
                    emit(site, f"/category/{j}-{left}.html", "Category", "", "navonly", body_html="", domain=None,
                         records=[])
                elif kind == "notfound":
                    t = emit(site, f"/missing/{left}-{j}.html", "Page not found",
                             "Sorry, the page you were looking for does not exist.", "notfound", domain=None,
                             records=[])
                    out[-1][1] = t["status"] = 404
                else:
                    titles = site.rng.sample(site.pages, min(6, len(site.pages)))
                    text = "\n\n".join(f"{t} - read more" for _, t in titles)
                    emit(site, f"/tag/{site.rng.choice(NOUN)}-{left}-{j}.html", "Posts tagged", text, "tag",
                         domain=None, records=[])
            left -= k
    for _ in range(counts["redirect"]):
        site = rng.choice([s for s in sites if s.kind == "subject"])
        path, _ = rng.choice(site.pages)
        url = unique(f"https://{site.host}/old{path}")
        out.append([url, 301, {"Location": f"https://{site.host}{path}", "Content-Length": "0"}, b"",
                    dict(url=url, host=site.host, site_kind=site.kind, kind="redirect", status=301, gold="",
                         records=[], domain=None, robots_ok=None)])

    # PDFs: our own text set in two columns (one column for some).
    for j in range(counts["pdf"]):
        site = rng.choice([s for s in sites if s.kind == "subject"])
        s = rng.choice(SUBJECTS)
        doc_id, chunk = by_subject[s][(taken[s] + j) % len(by_subject[s])]
        text = chunk
        cols = 2 if rng.random() < 0.75 else 1
        title = f"Lecture notes: {title_of(chunk)}"
        pdf = make_pdf(title, text, random.Random(f"{seed}-pdf-{j}"), columns=cols)
        url = unique(f"https://{site.host}/files/notes-{j}.pdf")
        out.append([url, 200, {"Content-Type": "application/pdf"}, pdf,
                    dict(url=url, host=site.host, site_kind=site.kind, kind="pdf", status=200, gold=text,
                         columns=cols, domain=s, doc_id=doc_id, records=[], lang="en", robots_ok=None)])

    content = [o for o in out if o[4]["kind"] == "content" and o[4].get("domain") in SUBJECTS]
    # Exact copies on mirror sites; session-id copies on the same host; normalised and near copies elsewhere.
    for kind in ("exact", "normalised", "near"):
        left = counts[kind]
        while left > 0:
            site = new_site("mirror")
            site.smart = site.broken = site.charset_lie = site.invisible = site.author_box = False
            k = min(left, site.rng.randint(5, 25))
            for _ in range(k):
                src = rng.choice(content)
                gold = src[4]["gold"]
                if kind == "normalised":
                    gold = re.sub(r"[ \t]+", "  ", gold).upper() if rng.random() < 0.3 else re.sub(r" ", "  ", gold)
                if kind == "near":
                    gold = _word_edit(gold, rng, 5)
                if kind == "exact":
                    url = unique(f"https://{site.host}/copy/{len(out)}.html")
                    t = dict(src[4], url=url, host=site.host, site_kind="mirror", dup_of=src[0], dup_kind="exact",
                             licence=site.licence, licence_tag=site.licence_tag, tdm_reserved=site.tdm)
                    out.append([url, 200, dict(src[2]), src[3], t])
                    continue
                emit(site, f"/repost/{len(out)}.html", "Repost", gold, "content", domain=src[4]["domain"],
                     doc_id=src[4].get("doc_id"), records=[], dup_of=src[0], dup_kind=kind)
            left -= k
    for _ in range(counts["session"]):
        src = rng.choice(content)
        sid = hashlib.sha256(f"{seed}{len(out)}".encode()).hexdigest()[:10]
        url = unique(src[0] + f"{'&' if '?' in src[0] else '?'}session={sid}")
        out.append([url, 200, dict(src[2]), src[3], dict(src[4], url=url, dup_of=src[0], dup_kind="exact")])
    # Chains: an article edited a little at a time, each revision kept at its own URL.
    chain_len = 10
    for c in range(max(1, counts["chain"] // chain_len)):
        site = new_site("wiki")
        site.smart = site.broken = site.charset_lie = site.invisible = site.author_box = False
        src = rng.choice(content)
        text = src[4]["gold"]
        first = None
        for v in range(chain_len):
            if v:
                text = _word_edit(text, site.rng, max(2, len(text.split()) // 60))
            t = emit(site, f"/wiki/article-{c}?rev={v}", f"Article {c}", text, "content", domain=src[4]["domain"],
                     records=[], chain=c, revision=v)
            first = first or t["url"]
            t.update(dup_of=first if v else src[0], dup_kind="chain")

    # Robots files, one per host, and the robots verdict for every page.
    by_host = {s.host: s for s in sites}
    for o in out:
        site = by_host.get(o[4]["host"])
        if site:
            robots = site.robots()
            o[4]["robots_ok"] = allowed(robots, AGENT, o[0])
            o[4]["robots_ok_any"] = allowed(robots, "*", o[0])
    rng.shuffle(out)
    for s in sites:
        url = f"https://{s.host}/robots.txt"
        out.append([url, 200, {"Content-Type": "text/plain"}, s.robots().encode(),
                    dict(url=url, host=s.host, site_kind=s.kind, kind="robots", status=200, gold=s.robots(),
                         robots_kind=s.robots_kind, records=[], domain=None, robots_ok=True)])
    return out


def _warc_member(url, status, headers, body, date, rid) -> bytes:
    reason = {200: "OK", 301: "Moved Permanently", 404: "Not Found"}[status]
    http = f"HTTP/1.1 {status} {reason}\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
    block = http.encode("latin-1") + body
    head = (f"WARC/1.0\r\nWARC-Type: response\r\nWARC-Target-URI: {url}\r\nWARC-Date: {date}\r\n"
            f"WARC-Record-ID: <urn:uuid:{rid}>\r\nContent-Type: application/http; msgtype=response\r\n"
            f"Content-Length: {len(block)}\r\n\r\n")
    return gzip.compress(head.encode() + block + b"\r\n\r\n", compresslevel=6, mtime=0)


def crawl_dir(seed: int = 0, pages: int = 4000) -> Path:
    return cache_dir() / f"crawl-s{seed}-p{pages}"


def make_mini_crawl(seed: int = 0, pages: int = 4000) -> Path:
    """Generate the crawl once into .lab-cache/ and return the path of its .warc.gz; truth.jsonl sits beside it."""
    d = crawl_dir(seed, pages)
    warc, truth = d / "crawl.warc.gz", d / "truth.jsonl"
    if warc.exists() and truth.exists():
        return warc
    d.mkdir(parents=True, exist_ok=True)
    out = _generate(seed, pages)
    rng = random.Random(f"dates-{seed}")
    info = (f"software: lab.crawl (generated, not fetched)\r\nseed: {seed}\r\npages: {pages}\r\n"
            f"note: every page is synthetic, made from One Course text on reserved example hosts\r\n").encode()
    members = [gzip.compress(f"WARC/1.0\r\nWARC-Type: warcinfo\r\nWARC-Date: 2026-07-01T00:00:00Z\r\n"
                             f"WARC-Record-ID: <urn:uuid:{hashlib.sha256(info).hexdigest()[:32]}>\r\n"
                             f"Content-Type: application/warc-fields\r\nContent-Length: {len(info)}\r\n\r\n".encode()
                             + info + b"\r\n\r\n", compresslevel=6, mtime=0)]
    lines = []
    for i, (url, status, headers, body, t) in enumerate(out):
        month, day, hour, minute = rng.randint(1, 6), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59)
        date = f"2026-{month:02d}-{day:02d}T{hour:02d}:{minute:02d}:00Z"
        rid = hashlib.sha256(f"{seed}-{i}-{url}".encode()).hexdigest()[:32]
        members.append(_warc_member(url, status, headers, body, date, rid))
        lines.append(json.dumps(t, sort_keys=True, ensure_ascii=True))
    for path, data in ((warc, b"".join(members)), (truth, ("\n".join(lines) + "\n").encode())):
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return warc


def load_truth(seed: int = 0, pages: int = 4000) -> dict[str, dict]:
    """What the generator planted, by URL, in the order of the crawl."""
    make_mini_crawl(seed, pages)
    rows = (crawl_dir(seed, pages) / "truth.jsonl").read_text(encoding="utf8").splitlines()
    return {t["url"]: t for t in map(json.loads, rows)}
