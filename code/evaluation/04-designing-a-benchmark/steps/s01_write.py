from collections import Counter

from bench import benchmark

suite = benchmark(seed=1)  # 400 items: 50 of each of eight kinds
kinds = Counter(it.meta["kind"] for it in suite.items)
print(f"{len(suite.items)} items, {len(kinds)} kinds, items per kind {set(kinds.values())}")
for knob in ("new_words", "new_wording", "long"):
    print(f"{knob:<12} on for {sum(it.meta[knob] for it in suite.items)} items")
plain = [it for it in suite.items
         if not any(it.meta[k] for k in ("new_words", "new_wording", "long"))]
print(f"no knob on:  {len(plain)} items")
for it in suite.items[:8]:
    print(f"  {it.prompt!r:<46} -> {it.target}")
