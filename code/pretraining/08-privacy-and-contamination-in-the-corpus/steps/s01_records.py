from collections import Counter

from lab.crawl import load_truth

truth = load_truth(0, 4000)
pages = [t for t in truth.values() if t.get("gold")]  # the text the generator put on each page
by_url = {t["url"]: t for t in pages}


def planted(page):
    """The records the generator put on a page; a copy carries those of its original that it still contains."""
    if page.get("dup_of") in by_url:
        text = page["gold"].lower()
        return [r for r in by_url[page["dup_of"]]["records"] if r["value"].lower() in text]
    return page["records"]


kinds = Counter(r["kind"] for p in pages for r in planted(p))
print(f"{len(pages):,} pages with text; {sum(bool(planted(p)) for p in pages):,} carry planted records")
print("records by kind:", dict(sorted(kinds.items())))
print("pages with records, by kind of page:", dict(Counter(p["kind"] for p in pages if planted(p))))
print("a line of a staff directory:", next(p for p in pages if p["kind"] == "directory")["gold"].split("\n\n")[0])
