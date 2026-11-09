from collections import Counter

from lab.crawl import CANARY, load_truth
from lab.pipeline import STAGES, PipelineConfig, run_pipeline

truth = load_truth(0, 4000)
TARGETS = {"failed fetch": 1.0, "closed by robots.txt": 1.0, "other language": 0.95, "junk": 0.80,
           "canary": 1.0, "copy of a kept page": 0.90}  # the share of each planted class the pipeline must remove
KEEP = 0.85  # the share of the English articles whose text must reach the shards


def planted(t):
    """The planted class of a crawl record, from the truth file; None for what we want to keep."""
    if t["status"] != 200:
        return "failed fetch"
    if t.get("robots_ok") is False:
        return "closed by robots.txt"
    if CANARY in t.get("gold", ""):
        return "canary"
    if t["kind"] == "junk":
        return "junk"
    if t["kind"] == "content" and t["lang"] != "en":
        return "other language"
    return None


def accept(fate, kept_text):
    """The acceptance test: fate maps every URL to "kept" or the stage that removed it; kept_text maps kept URLs to
    their text. Returns the failures; an empty list passes."""
    fails, seen, removed = [], Counter(), Counter()
    survives = {t["dup_of"] for url, t in truth.items() if t.get("dup_of") and fate.get(url, "kept") == "kept"}
    for url, t in truth.items():
        if url.endswith("/robots.txt"):
            continue
        c = planted(t)
        if c is None and t.get("dup_of") in truth and fate.get(t["dup_of"], "kept") == "kept":
            c = "copy of a kept page"
        elif c is None and (t["kind"] != "content" or t.get("dup_of")):
            continue  # tag, quiz, directory and menu pages, copies of removed pages: no target either way
        seen[c] += 1  # c is None for an English article: it is lost if neither it nor a copy of it is kept
        removed[c] += fate.get(url, "kept") != "kept" and (c is not None or url not in survives)
    for c, target in TARGETS.items():
        if removed[c] < target * seen[c]:
            fails.append(f"{c}: removed {removed[c]} of {seen[c]}, needs {target:.0%}")
    if removed[None] > (1 - KEEP) * seen[None]:
        fails.append(f"English articles: lost {removed[None]} of {seen[None]}, may lose {1 - KEEP:.0%}")
    left = [r["value"] for url, text in kept_text.items() for r in truth[url]["records"] if r["value"] in text]
    if left:
        fails.append(f"personal data: {len(left)} planted values left in the kept text")
    return fails


print(f"{'stage left out':<16}  failing checks")
for stage in ("none", *STAGES[:-1]):  # a mutant pipeline without one stage; the acceptance test must fail
    report = run_pipeline(PipelineConfig(skip=(stage,), out=f"pretraining-09/mutant-{stage}"))
    failures = accept(report.fate, report.texts)
    print(f"{stage:<16}  {'; '.join(failures) or 'none: the test passes'}")
