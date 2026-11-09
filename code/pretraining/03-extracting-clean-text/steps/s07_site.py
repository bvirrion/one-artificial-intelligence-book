from collections import Counter, defaultdict

from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.extract import drop_boilerplate, html_blocks, line_scores, repeated_blocks

truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl())
           if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
blocks = {r.url: html_blocks(r.body.decode("utf8", errors="replace")) for r in records}
by_site = defaultdict(list)
for url, page in blocks.items():
    by_site[url.split("/")[2]].append(page)
repeated = {site: repeated_blocks(pages, at_least=3) for site, pages in by_site.items()}


def extract(url, article_links, site_rule):
    """Blocks of link density at most 0.5, unless inside <article>; without the text the site repeats."""
    kept = drop_boilerplate(blocks[url], 0.5, repeated[url.split("/")[2]] if site_rule else None, article_links)
    return "\n".join(b.text for b in kept)


print(f"{'rule':<28}{'precision':>10}{'recall':>8}{'reference lists':>17}")
for name, article_links, site_rule in (("link density", False, False), ("+ links inside <article>", True, False),
                                       ("+ text the site repeats", True, True)):
    total = Counter()
    for r in records:
        t = truth[r.url]
        if t["kind"] != "content":
            continue
        title = next(b.text for b in blocks[r.url] if b.tag == "h1")
        text = extract(r.url, article_links, site_rule)
        total += Counter(dict(zip("meg", line_scores(text, title + "\n" + t["gold"]), strict=True)))
        if t.get("references"):
            refs = t["gold"].split("Further reading")[1]
            total += Counter(dict(zip(("refs kept", "", "refs"), line_scores(text, refs), strict=True)))
    precision, recall, refs = total["m"] / total["e"], total["m"] / total["g"], total["refs kept"] / total["refs"]
    print(f"{name:<28}{precision:10.3f}{recall:8.3f}{refs:17.3f}")
