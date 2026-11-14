"""Chapter 10's helpers: the chapter's simulated web, an exact reader of its pages, and a vote
that turns the values the pages state into one answer."""
import math
import re
from collections import Counter
from itertools import combinations

from lab.websim import PUBLISHERS, TEMPLATES, Publisher, Web


def make_web(copiers=0):
    """The chapter's web: 60 companies and 60 towns from seed 10, and as many more sites as
    copiers, each republishing Quick Facts word for word."""
    extra = tuple(Publisher(f"Mirror {k}", f"mirror{k}.example", 1.0, (2020, 2026),
                            "Quick Facts") for k in range(copiers))
    return Web(10, companies=60, towns=60, publishers=PUBLISHERS + extra)


def read(text, entity, attribute):
    """The value a page states for an entity's attribute, or None. Pages follow fixed
    templates, so reading is exact: every error in this chapter comes from the pages."""
    pattern = re.escape(TEMPLATES[attribute]).replace(r"\{e\}", re.escape(entity))
    m = re.search(pattern.replace(r"\{v\}", "(.+?)") + "(?= |$)", text)
    return m[1] if m else None


def stated(web, q, k=5):
    """(value, page) for each of the top k pages that states the fact q asks for."""
    pages = [web.fetch(h.url) for h in web.search(q.text, k)]
    return [(v, p) for p in pages if (v := read(p.text, q.entity, q.attribute)) is not None]


def vote(pairs, weight=lambda page: 1.0, group=lambda page: page.url):
    """The value with the most weight; each group of pages counts once, by its first page."""
    seen, score = set(), Counter()
    for value, page in pairs:
        if group(page) not in seen:
            seen.add(group(page))
            score[value] += weight(page)
    return max(score, key=score.get) if score else None


def calibrate(web, known, k=20):
    """From questions with known answers: each publisher's quality, the share of its stated
    values that are right with a prior of one right and one wrong, its log-odds weight, and
    its group: publishers that share most of their wrong values are one source."""
    said, marks = {}, {}
    for i, q in enumerate(known):
        for value, page in stated(web, q, k):
            said[i, page.publisher] = value
            marks.setdefault(page.publisher, []).append(value == q.answer)
    quality = {s: (sum(m) + 1) / (len(m) + 2) for s, m in marks.items()}
    weight = {s: math.log(q / (1 - q)) for s, q in quality.items()}
    group = {s: s for s in marks}
    for a, b in combinations(sorted(marks), 2):
        both = [i for i in range(len(known)) if (i, a) in said and (i, b) in said]
        wrong = [i for i in both  # at least one of the two is wrong
                 if known[i].answer != said[i, a] or known[i].answer != said[i, b]]
        if wrong and sum(said[i, a] == said[i, b] for i in wrong) > len(wrong) / 2:
            group.update({s: group[a] for s, g in group.items() if g == group[b]})
    return quality, weight, group, marks
