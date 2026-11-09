import gzip
import statistics
from collections import Counter

from lab.crawl import AGENT, OTHER_AGENT, allowed, iter_warc, load_truth, make_mini_crawl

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
