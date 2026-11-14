import re

from bench import benchmark
from lab.chat import load_tokenizer
from lab.dedup import near_duplicates
from leak import mix

tok, bench = load_tokenizer(), benchmark(seed=5)
tests = [f"{it.prompt} {it.target}" for it in bench.items]
for variant in ("leak", "paraphrase"):
    convs = [re.sub(r"<\|\w+\|>", " ", c)  # one text per conversation
             for ids, _ in mix(variant, tok) for c in tok.decode(ids).split("<|begin|>") if c]
    for threshold in (0.8, 0.5, 0.3):
        clusters = near_duplicates(tests + convs, threshold=threshold, k=2)
        hits = {i for c in clusters if c[-1] >= len(tests) for i in c if i < len(tests)}
        leaked = len(hits & set(range(40)))
        print(f"{variant:<10} Jaccard >= {threshold}: {leaked:>2} of the 40 leaked, "
              f"{len(hits) - leaked:>3} others")
