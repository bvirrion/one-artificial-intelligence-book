import re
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


PATTERNS = {"email": re.compile(r"\S+@\S+"),  # first attempts, one per kind
            "phone": re.compile(r"\+?\d[\d ()-]{8,}\d"),
            "card": re.compile(r"\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}")}


def find(text):
    """(kind, matched text) for every match of every pattern."""
    return [(kind, m.group()) for kind, p in PATTERNS.items() for m in p.finditer(text)]


found = Counter(kind for p in pages for kind, _ in find(p["gold"]))
print("matches by kind:", dict(found))
print("on the directory line:", find(next(p for p in pages if p["kind"] == "directory")["gold"].split("\n\n")[0]))
