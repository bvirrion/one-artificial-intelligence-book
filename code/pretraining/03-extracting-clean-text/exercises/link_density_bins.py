"""Exercise 6: every block of every article page, by link density, with how many of them are gold text."""
from collections import Counter

from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.extract import html_blocks

truth = load_truth(0, 4000)
EDGES = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
count = Counter()
for r in iter_warc(make_mini_crawl()):
    t = truth.get(r.url)
    if r.status != 200 or not t or t["kind"] != "content" or "text/html" not in r.http["Content-Type"]:
        continue
    gold = {" ".join(line.split()) for line in t["gold"].splitlines() if line.strip()}
    for b in html_blocks(r.body.decode("utf8", errors="replace")):
        edge = next(i for i, e in enumerate(EDGES) if b.link_density <= e)
        count[edge, b.text in gold, b.in_article] += 1
print(f"{'link density':<14}{'gold':>8}{'not gold':>10}{'gold in <article>':>19}")
for i, e in enumerate(EDGES):
    low = f"{EDGES[i - 1]:.1f}" if i else "0"
    gold = count[i, True, True] + count[i, True, False]
    other = count[i, False, True] + count[i, False, False]
    print(f"{('= 0' if not i else f'({low}, {e:.1f}]'):<14}{gold:8d}{other:10d}{count[i, True, True]:19d}")
