import random
from collections import Counter

from lab.crawl import CANARY, load_truth, quiz_item
from lab.privacy import find_pii, overlap_report, scrub

pages = [t["gold"] for t in load_truth(0, 4000).values() if t.get("gold")]
rng, test = random.Random(2026), []
while len(test) < 300:  # the benchmark of the canary search
    item = "Q: {} A: {}".format(*quiz_item(rng))
    test += [item] if item not in test else []

found = [find_pii(p) for p in pages]
counts = Counter(s.kind for spans in found for s in spans)
pages_with = Counter(k for spans in found for k in {s.kind for s in spans})
scrubbed = [scrub(p) for p in pages]
kept = [p for p in scrubbed if CANARY not in p]
overlap = overlap_report(kept, test)
print(f"PRE-TRAINING REPORT: {len(pages):,} pages")
print("personal data found, by kind (spans, pages):", {k: (counts[k], pages_with[k]) for k in sorted(counts)})
print(f"left after scrubbing: {sum(len(find_pii(p)) for p in scrubbed)} spans")
print(f"pages removed for the canary: {len(pages) - len(kept)}")
print(f"benchmark items in what is left: {overlap['exact']} exact and {overlap['near']} near of {overlap['items']}")
print("not checked: names without contact data, other kinds of personal data, reworded benchmark items")
