import random

from lab.crawl import CANARY, load_truth, quiz_item

pages = [t for t in load_truth(0, 4000).values() if t.get("gold")]
rng, test = random.Random(2026), []
while len(test) < 300:  # our benchmark: 300 distinct items from the crawl's own templates
    item = "Q: {} A: {}".format(*quiz_item(rng))
    test += [item] if item not in test else []
print("the canary line:", CANARY)
marked = [p["gold"] for p in pages if CANARY in p["gold"]]
unmarked = [p["gold"] for p in pages if CANARY not in p["gold"]]
print(f"pages carrying the canary: {len(marked)}; pages of quiz items: {sum(p['kind'] == 'quiz' for p in pages)}")
in_marked = {t for t in test if any(t in g for g in marked)}
in_unmarked = {t for t in test if any(t in g for g in unmarked)}
print(f"benchmark items written word for word in the crawl: {len(in_marked | in_unmarked)} of {len(test)};"
      f" on a page with the canary: {len(in_marked)}; on a page without it: {len(in_unmarked)}, of which only there:"
      f" {len(in_unmarked - in_marked)}")
print("one found only without the canary:", next(t for t in test if t in in_unmarked - in_marked))
