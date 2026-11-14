"""Write the chart data of ch. 5: the leak's gain on three parts of the benchmark, what the
two searches of the data flag, and the ordering test's shard statistics."""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from bench import benchmark, reworded  # noqa: E402
from lab.dedup import near_duplicates  # noqa: E402
from lab.evalstats import paired_diff  # noqa: E402
from lab.harness import run  # noqa: E402
from lab.privacy import overlap_report  # noqa: E402
from leak import mix, tuned  # noqa: E402
from order import shard_stats  # noqa: E402

OUT = ROOT / "figdata/evaluation/05-contamination"
OUT.mkdir(parents=True, exist_ok=True)
bench = benchmark(seed=5)
clean, leak = tuned("clean"), tuned("leak")

rows = []
parts = {"leaked": bench.items[:40], "reworded": tuple(reworded(it) for it in bench.items[:40]),
         "other": bench.items[40:], "all": bench.items}
names = {"leaked": "leaked 40", "other": "other 360", "reworded": "leaked, reworded",
         "all": "all 400"}
for i, (key, items) in enumerate(parts.items()):
    suite = bench.replace(items=items, name=names[key])
    a, b = (list(run(suite, m).per_item("passed").values()) for m in (leak, clean))
    iv = paired_diff(a, b).interval
    rows.append(f"{i},{key},{iv.estimate:.4f},{iv.low:.4f},{iv.high:.4f}")
(OUT / "gains.csv").write_text("y,part,gain,low,high\n" + "\n".join(rows) + "\n", encoding="utf8")

tests = [f"{it.prompt} {it.target}" for it in bench.items]
rows = []
for variant in ("leak", "paraphrase"):
    data = mix(variant, leak.tok)
    text = [re.sub(r"<\|\w+\|>", " ", leak.tok.decode(ids)) for ids, _ in data]
    found = overlap_report(text, tests, n=8, k=3, near=0.5)
    hits = set(found["exact_items"] + found["near_items"])
    counts = [(len(hits & set(range(40))), len(hits - set(range(40))))]
    convs = [re.sub(r"<\|\w+\|>", " ", c) for ids, _ in data
             for c in leak.tok.decode(ids).split("<|begin|>") if c]
    for threshold in (0.8, 0.3):
        clusters = near_duplicates(tests + convs, threshold=threshold, k=2)
        hits = {i for c in clusters if c[-1] >= len(tests) for i in c if i < len(tests)}
        counts.append((len(hits & set(range(40))), len(hits - set(range(40)))))
    for method, (found_leaked, others) in zip(("ngram", "minhash08", "minhash03"), counts,
                                               strict=True):
        rows.append(f"{variant},{method},{found_leaked},{others}")
(OUT / "found.csv").write_text("variant,method,leaked,others\n" + "\n".join(rows) + "\n",
                               encoding="utf8")

s_clean, s_leak = shard_stats(clean, bench.items), shard_stats(leak, bench.items)
rows = [f"{i},{a:.3f},{b:.3f},{int(i < 10)}" for i, (a, b) in enumerate(zip(s_clean, s_leak,
                                                                          strict=True))]
(OUT / "shards.csv").write_text("shard,clean,leak,read\n" + "\n".join(rows) + "\n", encoding="utf8")
