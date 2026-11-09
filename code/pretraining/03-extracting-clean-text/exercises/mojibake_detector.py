"""Exercise 8: two page-level detectors of mojibake, scored against the crawl's truth and run on clean languages."""
import re
import time
from collections import Counter

from lab.corpus import LANGUAGES, load_language
from lab.crawl import iter_warc, load_truth, make_mini_crawl
from lab.extract import html_to_text, repair_mojibake

truth = load_truth(0, 4000)
SUSPECT = re.compile("[\\u00c2\\u00c3\\u00e2][\\u0080-\\u00bf\\u2018-\\u2122\\u0152-\\u0178]")  # a lead and a tail


def by_repair(text):
    return repair_mojibake(text) != text


def by_rate(text, per_thousand=0.2):
    return 1000 * len(SUSPECT.findall(text)) / max(1, len(text)) >= per_thousand


pages = [(r.url, html_to_text(r.body.decode("utf8", errors="replace"))) for r in iter_warc(make_mini_crawl())
         if r.status == 200 and "text/html" in r.http["Content-Type"] and truth[r.url]["kind"] == "content"]
for name, detect in (("the repair changes it", by_repair), ("suspect pairs >= 0.2/1000", by_rate)):
    start, score = time.perf_counter(), Counter()
    for url, text in pages:
        score[detect(text), truth[url]["mojibake"]] += 1
    mb = sum(len(t) for _, t in pages) / 1e6
    seconds = time.perf_counter() - start
    print(f"{name:<28} found {score[True, True]:3d} of {score[True, True] + score[False, True]} planted,"
          f" {score[True, False]} false alarms, {mb / seconds:6.1f} MB/s on this laptop")
    print("  flagged among the clean languages:", {lang: detect(load_language(lang)) for lang in LANGUAGES})
