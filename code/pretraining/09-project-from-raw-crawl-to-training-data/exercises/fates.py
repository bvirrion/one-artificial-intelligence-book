"""Exercise 2: the English articles of the unseen crawl that the pipeline lost, with the stage and reason, and the
first words of each."""
from collections import Counter

from _step import run
from lab.crawl import crawl_dir, make_mini_crawl
from lab.pipeline import PipelineConfig, run_pipeline

ns = run("s15_unseen.py", stop="\nwhole = ")
truth, planted = ns["truth"], ns["planted"]
cut = crawl_dir(1, 5000) / "cut.warc.gz"
cut.write_bytes(make_mini_crawl(1, 5000).read_bytes()[:-300])
report = run_pipeline(PipelineConfig(seed=1, pages=5000, warc=str(cut), out="pretraining-09/exercise"))
survives = {t["dup_of"] for url, t in truth.items() if t.get("dup_of") and report.fate.get(url, "kept") == "kept"}
lost = [url for url, t in truth.items() if not url.endswith("/robots.txt") and planted(t) is None
        and t["kind"] == "content" and not t.get("dup_of") and report.fate.get(url, "kept") != "kept"
        and url not in survives]
print(f"English articles lost: {len(lost)}")
print("by stage and reason:", dict(Counter(report.fate[u] for u in lost).most_common()))
print("by domain:", dict(Counter(truth[u]["domain"] for u in lost).most_common()))
for url in lost:
    t = truth[url]
    words = " ".join(t["gold"].split()[:12])
    print(f"{report.fate[url]:<22} {t['domain']:<10} {len(t['gold']):6,d} chars  {words}")
