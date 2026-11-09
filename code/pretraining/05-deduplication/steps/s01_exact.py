import hashlib
import json
from collections import defaultdict

from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.extract import drop_boilerplate, html_blocks, html_to_text, repair_mojibake, repeated_blocks, strip_invisible
from lab.runcache import cache_dir

OUT = cache_dir() / "pretraining-05"


def decode(body):
    try:
        return body.decode("utf8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl()) if r.status == 200 and "text/html" in r.http["Content-Type"]]
blocks = {r.url: html_blocks(decode(r.body)) for r in records}
by_site = defaultdict(list)
for url, page in blocks.items():
    by_site[url.split("/")[2]].append(page)
repeated = {site: repeated_blocks(pages) for site, pages in by_site.items()}
pages = []
for r in records:
    kept = drop_boilerplate(blocks[r.url], 0.5, repeated[r.url.split("/")[2]])
    t = truth[r.url]
    text = strip_invisible(repair_mojibake("\n".join(b.text for b in kept)))
    pages.append({"url": r.url, "sha_bytes": hashlib.sha256(r.body).hexdigest(), "text": text,
                  "raw": html_to_text(decode(r.body)), "kind": t["kind"], "domain": t.get("domain"),
                  "dup_of": t.get("dup_of"), "dup_kind": t.get("dup_kind"), "chain": t.get("chain")})
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "pages.jsonl", "w", encoding="utf8") as f:
    f.writelines(json.dumps(p) + "\n" for p in pages)


def twins(key):
    """The URLs of pages that share their key with at least one other page."""
    groups = defaultdict(list)
    for p in pages:
        groups[key(p)].append(p["url"])
    return {u for g in groups.values() if len(g) > 1 for u in g}, len(groups)


by_bytes, n_bytes = twins(lambda p: p["sha_bytes"])
by_text, n_text = twins(lambda p: hashlib.sha256(p["text"].encode("utf8")).hexdigest())
print(f"{len(pages)} pages: {n_bytes} distinct HTML bodies, {n_text} distinct extracted texts")
print(f"{'planted copies':<16}{'pages':>6}{'same bytes':>12}{'same text':>11}")
for kind in ("exact", "normalised", "near", "chain"):
    group = [p for p in pages if p["dup_kind"] == kind]
    print(f"{kind:<16}{len(group):6d}{sum(p['url'] in by_bytes for p in group):12d}"
          f"{sum(p['url'] in by_text for p in group):11d}")
unplanted = [p for p in pages if not p["dup_kind"] and p["url"] in by_text]
print(f"other pages with a twin text: {len(unplanted)}, of which empty {sum(not p['text'] for p in unplanted)}")
