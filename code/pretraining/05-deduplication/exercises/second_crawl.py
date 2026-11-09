"""Exercise: the same pipeline, thresholds untouched, on a second generated crawl with other planted rates."""
import itertools
from collections import Counter, defaultdict

from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.dedup import near_duplicates
from lab.extract import drop_boilerplate, html_blocks, repair_mojibake, repeated_blocks, strip_invisible


def decode(body):
    try:
        return body.decode("utf8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


def extract(seed, n):
    """The non-empty pages of a generated crawl, extracted as in chapter 3, with their planted truth."""
    truth = load_truth(seed, n)
    records = [r for r in iter_warc(make_mini_crawl(seed, n))
               if r.status == 200 and "text/html" in r.http["Content-Type"]]
    blocks = {r.url: html_blocks(decode(r.body)) for r in records}
    by_site = defaultdict(list)
    for url, page in blocks.items():
        by_site[url.split("/")[2]].append(page)
    repeated = {site: repeated_blocks(pages) for site, pages in by_site.items()}
    pages = []
    for r in records:
        text = "\n".join(b.text for b in drop_boilerplate(blocks[r.url], 0.5, repeated[r.url.split("/")[2]]))
        if text:
            pages.append(dict(truth[r.url], text=strip_invisible(repair_mojibake(text))))
    return pages


def score(pages, threshold=0.8):
    by_url = {p["url"]: p for p in pages}

    def root(p):
        while p.get("dup_of") and p["dup_of"] in by_url:
            p = by_url[p["dup_of"]]
        return p["url"]

    family = defaultdict(list)
    for i, p in enumerate(pages):
        family[root(p)].append(i)
    true = {pair for f in family.values() for pair in itertools.combinations(f, 2)}
    clusters = near_duplicates([p["text"] for p in pages], threshold)
    found = {pair for c in clusters for pair in itertools.combinations(c, 2)}
    return len(true), len(found & true) / max(1, len(found)), len(found & true) / max(1, len(true))


print(f"{'crawl':<22}{'pages':>6}{'planted copies':>16}{'true pairs':>12}{'precision':>11}{'recall':>8}")
for seed, n in ((0, 4000), (1, 5000)):
    pages = extract(seed, n)
    planted = Counter(p.get("dup_kind") for p in pages if p.get("dup_kind"))
    true, precision, recall = score(pages)
    print(f"{f'seed {seed}, {n} pages':<22}{len(pages):6d}{sum(planted.values()):16d}{true:12d}"
          f"{precision:11.3f}{recall:8.3f}")
