import re

from bench import benchmark, reworded
from lab.evalstats import paired_diff
from lab.harness import run
from lab.privacy import overlap_report
from leak import mix, tuned

bench = benchmark(seed=5)
tests = [f"{it.prompt} {it.target}" for it in bench.items]
leaked = bench.replace(items=bench.items[:40], name="leaked 40")
print(f"in the benchmark: {bench.items[7].prompt!r}   in the logs: "
      f"{reworded(bench.items[7]).prompt!r}")
clean = list(run(leaked, tuned("clean")).per_item("passed").values())
for variant in ("leak", "paraphrase"):
    model = tuned(variant)
    text = [re.sub(r"<\|\w+\|>", " ", model.tok.decode(ids))
            for ids, _ in mix(variant, model.tok)]
    found = overlap_report(text, tests, n=8, k=3, near=0.5)
    hits = set(found["exact_items"] + found["near_items"]) & set(range(40))
    gain = paired_diff(list(run(leaked, model).per_item("passed").values()), clean)
    print(f"{variant:<10} overlap flags {len(hits):>2} of the 40 leaked   "
          f"gain on the 40 {gain.interval}")
