import gzip
import hashlib
import html
import re
import sys
import time
from contextlib import contextmanager

from lab.chat import load_tokenizer
from lab.crawl import make_mini_crawl

sys.stdout.reconfigure(line_buffering=True)
BUDGET = []


@contextmanager
def stage(name, bytes_in):
    """Time a block of work, and keep the bytes it took in and gave out."""
    record = {"stage": name, "in": bytes_in, "out": 0}
    start = time.perf_counter()
    yield record
    record["seconds"] = time.perf_counter() - start
    BUDGET.append(record)


def report():
    total = sum(r["seconds"] for r in BUDGET) or 1.0
    print(f"{'stage':<10}{'seconds':>9}{'share':>8}{'MB in':>9}{'MB out':>9}")
    for r in BUDGET:
        share = r["seconds"] / total
        print(f"{r['stage']:<10}{r['seconds']:9.2f}{share:8.1%}{r['in'] / 1e6:9.2f}{r['out'] / 1e6:9.2f}")


def read_warc(path):
    """Each record of a .warc.gz file: its URL, its HTTP status line and headers, and its body."""
    data, records, at = gzip.decompress(path.read_bytes()), [], 0
    while at < len(data):
        end = data.index(b"\r\n\r\n", at)
        warc = dict(line.split(": ", 1) for line in data[at:end].decode().split("\r\n")[1:])
        block = data[end + 4 : end + 4 + int(warc["Content-Length"])]
        http, _, body = block.partition(b"\r\n\r\n")
        records.append((warc.get("WARC-Target-URI"), http.decode("latin-1"), body))
        at = end + 4 + len(block) + 4
    return records


END = '<footer|<div class="footer|<aside|<div class="side|<div class="newsletter'  # where this crawl's content stops


def extract(body):
    """The text between the page's title and its footer or side bar, without tags."""
    text = body.decode("utf8", errors="replace")  # a byte that is not UTF-8 becomes U+FFFD
    text = re.sub(r"(?s)<(script|style)\b.*?</\1>", "", text)
    main = re.search(rf"(?s)<h1>.*?(?={END})", text)
    text = main.group(0) if main else ""
    text = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"</(p|h1|h2|li|pre)>", "\n", text)))
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def nbytes(texts):
    return sum(len(t.encode("utf8", errors="surrogateescape")) for _, t in texts)


path = make_mini_crawl()
with stage("fetch", path.stat().st_size) as s:
    records = read_warc(path)
    s["out"] = sum(len(body) for _, _, body in records)
pages = [(url, body) for url, http, body in records if http.startswith("HTTP/1.1 200") and "text/html" in http]
print(f"{len(records)} records, {len(pages)} HTML pages with status 200")
with stage("extract", s["out"]) as s:
    texts = [(url, extract(body)) for url, body in pages]
    s["out"] = nbytes(texts)
with stage("filter", s["out"]) as s:
    texts = [(url, t) for url, t in texts if len(t) >= 500 and sum(c.isalpha() for c in t) / len(t) >= 0.6]
    s["out"] = nbytes(texts)
print(f"{len(texts)} pages pass the filter")
with stage("dedup", s["out"]) as s:
    seen, kept = set(), []
    for url, t in texts:
        digest = hashlib.sha256(t.encode("utf8", errors="surrogateescape")).digest()
        if digest not in seen:
            seen.add(digest)
            kept.append((url, t))
    s["out"] = nbytes(kept)
print(f"{len(kept)} pages after removing exact copies")
print(f"{sum(chr(0xFFFD) in t for _, t in kept)} of them hold a replacement character")
tok = load_tokenizer()
with stage("tokenise", s["out"]) as s:
    ids = [(url, tok.encode(t)) for url, t in kept]
    n = sum(len(d) for _, d in ids)
    s["out"] = 2 * n
print(f"{n} tokens, {n / s['seconds']:,.0f} tokens per second")
report()
