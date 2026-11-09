"""lab.crawl: the generated crawl reads back whole, its truth matches its records, and robots rules follow RFC 9309."""
import gzip
import hashlib
import random

import pytest
from lab.crawl import (
    CANARY,
    allowed,
    iter_warc,
    load_truth,
    luhn_ok,
    make_mini_crawl,
    make_pdf,
    mojibake,
    parse_record,
    quiz_item,
    smarten,
)


@pytest.fixture(scope="module")
def crawl():
    warc = make_mini_crawl(0, 4000)
    return warc, load_truth(0, 4000)


def test_every_record_reads_and_has_its_truth(crawl):
    warc, truth = crawl
    records = list(iter_warc(warc))
    assert records[0].warc["WARC-Type"] == "warcinfo"
    urls = [r.url for r in records[1:]]
    assert urls == list(truth) and len(set(urls)) == len(urls) == 4278


def test_the_crawl_is_the_same_bytes_every_time(crawl):
    warc, _ = crawl
    assert hashlib.sha256(warc.read_bytes()).hexdigest()[:12] == "233de3c8cb91"


def test_a_cut_file_raises_or_is_counted(crawl, tmp_path):
    warc, _ = crawl
    cut = tmp_path / "cut.warc.gz"
    cut.write_bytes(warc.read_bytes()[:-50])
    with pytest.raises(ValueError, match="cut short"):
        sum(1 for _ in iter_warc(cut))
    problems = []
    assert sum(1 for _ in iter_warc(cut, problems)) == 4278 and len(problems) == 1


def test_a_short_block_is_truncated():
    raw = b"WARC/1.0\r\nWARC-Type: resource\r\nContent-Length: 10\r\n\r\nabc"
    with pytest.raises(ValueError, match="truncated"):
        parse_record(raw)
    assert gzip.decompress(gzip.compress(b"x", mtime=0)) == b"x"


def test_planted_duplicates_are_the_only_duplicates(crawl):
    _, truth = crawl
    seen = {}
    for t in truth.values():
        if t["kind"] == "content" and not t.get("dup_of"):
            assert t["gold"] not in seen, (t["url"], seen.get(t["gold"]))
            seen[t["gold"]] = t["url"]


def test_robots_longest_match_and_wildcards():
    robots = "User-agent: *\nDisallow: /private/\nAllow: /private/notice.html\nDisallow: /*?session=\nDisallow: /*.pdf$\n"
    assert allowed(robots, "lab-crawler", "https://a.example/private/notice.html")
    assert not allowed(robots, "lab-crawler", "https://a.example/private/x.html")
    assert not allowed(robots, "lab-crawler", "https://a.example/p.html?session=12")
    assert not allowed(robots, "lab-crawler", "https://a.example/f/n.pdf")
    assert allowed(robots, "lab-crawler", "https://a.example/f/n.pdf?x=1")
    named = "User-agent: lab-crawler\nDisallow: /\n\nUser-agent: *\nAllow: /\n"
    assert not allowed(named, "lab-crawler", "https://a.example/x") and allowed(named, "other", "https://a.example/x")


def test_text_damage_and_checks():
    assert mojibake(smarten("it's")) == "it\u00e2\u20ac\u2122s"
    assert luhn_ok("79927398713") and not luhn_ok("79927398710")
    q, a = quiz_item(random.Random(1))
    assert q.endswith("?") and a.isdigit()
    assert "canary" in CANARY


def test_pdf_is_a_pdf():
    pdf = make_pdf("T", "word " * 2000, random.Random(0))
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF") and pdf.count(b"/Type /Page ") >= 2
