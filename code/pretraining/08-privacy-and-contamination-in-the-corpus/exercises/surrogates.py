"""Exercise 5: scrubbing with invented values of the same form in place of placeholders. The near duplicates and the
distinct paragraphs of the pages with records, as in s07, for placeholders and for surrogates."""
import random
from collections import Counter

from _step import run
from lab.dedup import near_duplicates
from lab.privacy import find_pii, plant_records

ns = run("s07_scrub.py", stop="texts = [")
pages, planted, scrub = ns["pages"], ns["planted"], ns["scrub"]
fake = plant_records(7, 5000)
rng = random.Random(0)


def surrogate(text):
    """Every span find_pii reports replaced by a value of its kind from another invented record, drawn at random."""
    out, last = [], 0
    for s in find_pii(text):
        r = rng.choice(fake)
        out += [text[last:s.start], getattr(r, s.kind)]
        last = s.end
    return "".join(out + [text[last:]])


texts = [p["gold"] for p in pages if planted(p)]
for name, ts in (("as written", texts), ("placeholders", [scrub(t) for t in texts]),
                 ("surrogates", [surrogate(t) for t in texts])):
    clusters = near_duplicates(ts)
    paragraphs = Counter(q for t in ts for q in t.split("\n\n"))
    print(f"{name:>13}: {len(clusters)} clusters, {sum(map(len, clusters))} pages in them; {len(paragraphs):,} distinct"
          f" paragraphs, the commonest {paragraphs.most_common(1)[0][1]} times")
print("a directory line with surrogates:", next(q for t in texts for q in surrogate(t).split("\n")
                                                if "volunteer" in q))
