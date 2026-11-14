import re

from bench import benchmark
from lab.chat import load_tokenizer
from lab.privacy import overlap_report
from leak import mix

tok, bench = load_tokenizer(), benchmark(seed=5)
tests = [f"{it.prompt} {it.target}" for it in bench.items]  # what a leak would contain
sizes = [len(t.split()) for t in tests]
print(f"items of {min(sizes)} to {max(sizes)} words; under 8: {sum(n < 8 for n in sizes)}")
for variant in ("clean", "leak"):
    text = [re.sub(r"<\|\w+\|>", " ", tok.decode(ids))  # the files as plain words
            for ids, _ in mix(variant, tok)]
    found = overlap_report(text, tests, n=8, k=3, near=0.5)
    hits = set(found["exact_items"])
    print(f"{variant:<6} exact {found['exact']:>3}: {len(hits & set(range(40)))} of the 40 "
          f"leaked, {len(hits - set(range(40)))} others   near {found['near']}")
