from collections import Counter

from lab.crawl import load_truth
from lab.dedup import near_duplicates
from lab.privacy import find_pii, scrub

truth = load_truth(0, 4000)
pages = [t for t in truth.values() if t.get("gold")]  # the text the generator put on each page
by_url = {t["url"]: t for t in pages}


def planted(page):
    """The records the generator put on a page; a copy carries those of its original that it still contains."""
    if page.get("dup_of") in by_url:
        text = page["gold"].lower()
        return [r for r in by_url[page["dup_of"]]["records"] if r["value"].lower() in text]
    return page["records"]


def find(text):
    """The lab's detector: tight patterns, the Luhn check, and names only just before contact data on one line."""
    return [(s.kind, s.text) for s in find_pii(text)]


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


texts = [p["gold"] for p in pages if planted(p)]
scrubbed = [scrub(t) for t in texts]
for name, ts in (("before scrubbing", texts), ("after scrubbing", scrubbed)):
    clusters = near_duplicates(ts)
    print(f"{name}: {len(clusters)} clusters of near duplicates, {sum(map(len, clusters))} of {len(ts)} pages in them")
paragraphs = Counter(q for t in scrubbed for q in t.split("\n\n"))
print(f"distinct paragraphs: {len({q for t in texts for q in t.split(chr(10) * 2)}):,} before,"
      f" {len(paragraphs):,} after; commonest after: {paragraphs.most_common(1)[0]}")


def drop_contact_paragraphs(text):
    """Keep the paragraphs with no placeholder: once scrubbed, a paragraph of contact data is a template."""
    return "\n\n".join(q for q in text.split("\n\n") if "<NAME>" not in q and "<EMAIL>" not in q and "<PHONE>" not in q)


kept = [t for t in map(drop_contact_paragraphs, scrubbed) if t]
clusters = near_duplicates(kept)
print(f"contact paragraphs dropped: {len(kept)} pages left, {len(clusters)} clusters, {sum(map(len, clusters))} pages"
      " in them")
