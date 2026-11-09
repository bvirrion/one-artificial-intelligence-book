import re
import unicodedata
from collections import Counter, defaultdict

from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.extract import drop_boilerplate, html_blocks, line_scores, repair_mojibake, repeated_blocks, strip_invisible


def decode(body):
    """UTF-8 when the bytes are valid UTF-8, else Windows-1252: a page that lies about its charset."""
    try:
        return body.decode("utf8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


truth = load_truth(0, 4000)
records = [r for r in iter_warc(make_mini_crawl())
           if r.status == 200 and r.http["Content-Type"].startswith("text/html")]
blocks = {r.url: html_blocks(decode(r.body)) for r in records}
by_site = defaultdict(list)
for url, page in blocks.items():
    by_site[url.split("/")[2]].append(page)
repeated = {site: repeated_blocks(pages, at_least=3) for site, pages in by_site.items()}


def extract(url, article_links, site_rule):
    """Blocks of link density at most 0.5, unless inside <article>; without the text the site repeats."""
    kept = drop_boilerplate(blocks[url], 0.5, repeated[url.split("/")[2]] if site_rule else None, article_links)
    return "\n".join(b.text for b in kept)


content = [r for r in records if truth[r.url]["kind"] == "content"]
lied = [r for r in content if decode(r.body) != r.body.decode("utf8", errors="replace")]
print(f"{len(lied)} pages are not UTF-8 though their header says so; the crawl planted", end=" ")
print(sum(truth[r.url]["charset_lie"] for r in content), "such pages")
text = {r.url: extract(r.url, True, True) for r in content}
changed = [r for r in content if repair_mojibake(text[r.url]) != text[r.url]]
planted = [r for r in content if truth[r.url]["mojibake"]]
print(f"the repair changes {len(changed)} pages: {sum(r in planted for r in changed)} of the {len(planted)} planted")
found = Counter(m for r in changed for m in re.findall("[\u00c2-\u00e2][^ -~]{1,2}", text[r.url]))
for bad, n in found.most_common(4):
    print(f"  {ascii(bad):<24} {n:6d} times, for {ascii(repair_mojibake(bad))}")
hidden = [r for r in content if truth[r.url]["invisible"]]
print(f"{'on the invisible pages':<26}{'in the HTML':>12}{'extracted':>10}{'NFKC':>6}")
for c in ("\u00ad", "\u00a0", "\u200b"):
    in_html = sum(decode(r.body).count(c) for r in hidden)
    kept = sum(text[r.url].count(c) for r in hidden)
    nfkc = sum(unicodedata.normalize("NFKC", text[r.url]).count(c) for r in hidden)
    print(f"  {unicodedata.name(c).lower():<24}{in_html:12d}{kept:10d}{nfkc:6d}")
GROUPS = ("mojibake", "charset_lie", "invisible", "clean")
FIXES = {"as read": str, "repaired": repair_mojibake,
         "+ NFKC": lambda t: unicodedata.normalize("NFKC", repair_mojibake(t)),
         "+ strip": lambda t: strip_invisible(repair_mojibake(t))}
print(f"{'line recall':<18}" + "".join(f"{name:>10}" for name in FIXES))
for group in GROUPS:
    pages = [r for r in content if next((g for g in GROUPS[:3] if truth[r.url][g]), "clean") == group]
    gold = sum(line_scores("", truth[r.url]["gold"])[2] for r in pages)
    found = [sum(line_scores(fix(text[r.url]), truth[r.url]["gold"])[0] for r in pages) for fix in FIXES.values()]
    print(f"{group} ({len(pages)})".ljust(18) + "".join(f"{n / gold:10.3f}" for n in found))
