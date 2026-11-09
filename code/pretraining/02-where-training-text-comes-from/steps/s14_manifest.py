import gzip
import hashlib
import json
import re
import statistics
from collections import Counter

from lab.corpus import LANGUAGES, load_documents, load_language, load_text
from lab.crawl import AGENT, LICENCES, OTHER_AGENT, allowed, iter_warc, load_truth, make_mini_crawl
from lab.runcache import cache_dir

path = make_mini_crawl()
records = iter_warc(path)
info = next(records)
print(f"== record 0, a {info.warc['WARC-Type']} record: what the file is")
print(info.body.decode().strip())
page = next(records)
print("== record 1, layer 1: the WARC headers, written by the crawler")
for name, value in page.warc.items():
    print(f"  {name}: {value}")
print("== layer 2: the HTTP reply, written by the server")
print(f"  status {page.status}")
for name, value in page.http.items():
    print(f"  {name}: {value}")
print("== layer 3: the page, written by the site")
html = page.body.decode("utf8")
print(f"  {len(page.body)} bytes, starting {html[:72]!r}")
start = html.index("<p>")
print(f"  the first paragraph: {html[start : start + 64]!r}")
print("== how many records?")
data = gzip.decompress(path.read_bytes())  # every gzip member, one after the other
print(f"  {len(data):,} bytes of records, {data.count(b'WARC/1.0')} record(s)")
records = [info, page, *records]
print(f"  iter_warc reads {len(records)} records, one gzip member each")
kinds = Counter((r.status, r.http.get("Content-Type", "-").split(";")[0]) for r in records[1:])
for (status, kind), n in kinds.most_common():
    print(f"  status {status}  {kind:<16}{n:6d}")
pages = [r for r in records if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
sizes = [len(r.body) for r in pages]
print(f"  {len(pages)} HTML pages, {sum(sizes) / 1e6:.2f} MB, median {statistics.median(sizes):,.0f} bytes")
print("== what the generator says it planted")
truth = load_truth(0, 4000)
for kind, n in Counter(t["kind"] for t in truth.values()).most_common():
    print(f"  {kind:<12}{n:6d}")
print("== the language header against the planted language")
print(f"  {'planted':<9}{'pages':>6}{'header right':>14}{'header wrong':>14}{'no header':>11}")
for lang in ("en", "fr", "nl", "es", "pt", "id", "hi", "ar"):
    said = [r.http.get("Content-Language") for r in pages if truth[r.url].get("lang") == lang]
    right, absent = said.count(lang), said.count(None)
    print(f"  {lang:<9}{len(said):6d}{right:14d}{len(said) - right - absent:14d}{absent:11d}")
print(f"== robots.txt for {AGENT!r}, read by lab.crawl.allowed (RFC 9309)")
robots, kinds = {}, {}
for r in records:
    if r.url.endswith("/robots.txt"):
        host = r.url.split("/")[2]
        robots[host], kinds[host] = r.body.decode(), truth[r.url]["robots_kind"]
table, wrong = Counter(), []
for r in records[1:]:
    ok = truth[r.url]["robots_ok"]
    if r.url.endswith("/robots.txt") or ok is None:
        continue
    host = r.url.split("/")[2]
    says = allowed(robots[host], AGENT, r.url)
    table[kinds[host], "pages"] += 1
    table[kinds[host], "closed"] += not ok
    table[kinds[host], "wrong"] += says != ok
    if says != ok:
        wrong.append(f"/{r.url.split('/', 3)[3]}: allowed says {says}, RFC 9309 says {ok}")
print(f"  {'robots.txt':<12}{'sites':>6}{'pages':>7}{'closed':>8}{'wrong':>7}")
for kind in ("open", "private", "agent", "optout", "pattern"):
    sites = sum(k == kind for k in kinds.values())
    print(f"  {kind:<12}{sites:6d}{table[kind, 'pages']:7d}{table[kind, 'closed']:8d}{table[kind, 'wrong']:7d}")
for line in wrong:
    print(f"  {line}")
print("== opt-out signals")
for agent in (AGENT, OTHER_AGENT, "any-other-bot"):
    shut = [h for h, text in robots.items() if not allowed(text, agent, f"https://{h}/")]
    print(f"  robots.txt shuts {agent!r} out of {len(shut)} of {len(robots)} sites")
meta = b'<meta name="tdm-reservation" content="1">'
reserved = [r for r in pages if meta in r.body]
open_ = [r for r in reserved if allowed(robots[r.url.split("/")[2]], AGENT, r.url)]
print(f"  {len(reserved)} pages reserve text and data mining in a meta tag;")
print(f"  robots.txt lets us fetch {len(open_)} of them")
print("== may we reuse a page? three readers of its licence")
NAMES = {url: name for name, url in LICENCES.items()}


def by_mention(html):
    """Any Creative Commons licence named anywhere in the page."""
    found = re.search(r"CC BY[-A-Z]* 4\.0|Creative Commons", html)
    return found and found.group(0)


def by_tag(html):
    """The licence the page links to with rel="license"."""
    found = re.search(r'<link rel="license" href="([^"]+)">', html)
    return found and NAMES[found.group(1)]


def by_tag_and_footer(html):
    """The tag, or else the footer's licence; nothing when the two disagree."""
    footer = re.search(r"available under (CC [-A-Z ]+ 4\.0)|All rights reserved", html)
    said = footer and (footer.group(1) or "all rights reserved")
    if by_tag(html) and said and said != by_tag(html):
        return None
    return by_tag(html) or said


def licence(url):
    """The planted licence; an exact copy keeps the licence of the page it copies."""
    t = truth[url]
    return truth[t["dup_of"]]["licence"] if t.get("dup_kind") == "exact" else t.get("licence")


print(f"  {'reader':<18}{'says open':>10}{'right':>7}{'wrong':>7}{'missed':>8}")
truly = {r.url for r in pages if (licence(r.url) or "").startswith("CC")}
for reader in (by_mention, by_tag, by_tag_and_footer):
    says = {r.url: reader(r.body.decode("utf8", errors="replace")) for r in pages}
    open_ = {url for url, name in says.items() if name and name.startswith("C")}
    right = sum(says[url] == licence(url) for url in open_)
    print(f"  {reader.__name__:<18}{len(open_):10d}{right:7d}{len(open_) - right:7d}{len(truly - open_):8d}")
talk = [r.url for r in pages if b"under a Creative Commons licence" in r.body]
print(f"  {len(talk)} pages talk about Creative Commons licences in their text;")
print(f"  a CC licence applies to {sum((licence(url) or '').startswith('CC') for url in talk)} of them")
print("== a provenance record for every document, and licence policies over them")


def record(source, origin, text, licence, fetched=None, robots=True, tdm=False):
    sha = hashlib.sha256(text.encode("utf8", errors="replace")).hexdigest()[:16]
    return dict(source=source, origin=origin, fetched=fetched, licence=licence, robots=robots, tdm=tdm,
                sha256=sha, chars=len(text))


manifest = []
for r in pages:
    html = r.body.decode("utf8", errors="replace")
    manifest.append(record("web", r.url, html, by_tag_and_footer(html), r.warc["WARC-Date"],
                           allowed(robots[r.url.split("/")[2]], AGENT, r.url), meta in r.body))
for _, doc_id, text in load_documents("base", "train"):
    manifest.append(record("books", f"one_course_corpus.txt.xz#{doc_id}", text, "CC BY-NC-SA 4.0"))
manifest.append(record("code", "code_sample.txt.xz", load_text("code"), "MIT"))
for lang in LANGUAGES[1:]:
    manifest.append(record("languages", f"languages/{lang}.txt.xz", load_language(lang), "CC BY-NC-SA 4.0"))
out = cache_dir() / "pretraining-02" / "manifest.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(m) + "\n" for m in manifest))
print(f"  {len(manifest)} records in {out.name}, for example:")
for key, value in manifest[0].items():
    print(f"    {key}: {value}")
REUSE, COMMERCIAL = ("CC BY 4.0", "CC BY-SA 4.0", "CC BY-NC-SA 4.0", "MIT"), ("CC BY 4.0", "CC BY-SA 4.0", "MIT")
POLICIES = {"everything": lambda m: True,
            "robots, tdm obeyed": lambda m: m["robots"] and not m["tdm"],
            "and reuse licence": lambda m: m["robots"] and not m["tdm"] and m["licence"] in REUSE,
            "and commercial": lambda m: m["robots"] and not m["tdm"] and m["licence"] in COMMERCIAL}
print(f"  {'millions of characters':<22}{'web':>7}{'books':>7}{'code':>7}{'langs':>7}")
for name, keep in POLICIES.items():
    kept = [sum(m["chars"] for m in manifest if m["source"] == s and keep(m)) / 1e6
            for s in ("web", "books", "code", "languages")]
    print(f"  {name:<22}" + "".join(f"{x:7.2f}" for x in kept))
