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


def score(find, kinds=("email", "phone", "card")):
    """Precision and recall per kind: a match is right if it is exactly a value planted on its page, of its kind."""
    right, wrong, missed, examples = Counter(), Counter(), Counter(), Counter()
    for p in pages:
        want = Counter((r["kind"], r["value"].lower()) for r in planted(p))
        got = Counter((kind, text.lower()) for kind, text in find(p["gold"]))
        for (kind, text), n in got.items():
            hit = min(n, want[(kind, text)])
            right[kind], wrong[kind] = right[kind] + hit, wrong[kind] + n - hit
            if n > hit:
                examples[(kind, p["kind"], text)] += n - hit
        for (kind, text), n in want.items():
            missed[kind] += max(0, n - got[(kind, text)])
    print(f"{'kind':>6}{'found':>7}{'wrong':>7}{'missed':>8}{'precision':>11}{'recall':>8}")
    for kind in kinds:
        n = right[kind] + wrong[kind]
        print(f"{kind:>6}{n:7,d}{wrong[kind]:7,d}{missed[kind]:8,d}{right[kind] / max(1, n):11.3f}"
              f"{right[kind] / max(1, right[kind] + missed[kind]):8.3f}")
    return examples


examples = score(find)
print("commonest wrong matches:", [(k, page, ascii(t)) for (k, page, t), _ in examples.most_common(6)])
