from lab.corpus import LANGUAGES, load_language
from lab.dedup import near_duplicates, stable_hash
from lab.langid import LangId
from lab.pipeline import PipelineConfig, Report, extract, read
from lab.quality import QualityFilter


def conserved(report):
    """The conservation check: each stage's input is the previous stage's output, each stage's input is its output
    plus what it removed, and every page has exactly one fate. Returns what does not add up."""
    wrong, rows = [], report.funnel
    for prev, row in zip(rows, rows[1:], strict=False):
        if row["in"] != prev["out"]:
            wrong.append(f"{row['stage']} reads {row['in']:,} but {prev['stage']} wrote {prev['out']:,}")
    for row in rows:
        gone = sum(row["removed"].values())
        if row["in"] != row["out"] + gone:
            wrong.append(f"{row['stage']}: {row['in']:,} in, {row['out']:,} out, {gone:,} removed")
    gone, first, last = sum(sum(row["removed"].values()) for row in rows), rows[0]["in"], rows[-1]["out"]
    kept = sum(f == "kept" for f in report.fate.values())
    if first != last + gone or len(report.fate) != first or kept != last:
        wrong.append(f"{first:,} pages: {last:,} out and {gone:,} removed; {len(report.fate):,} fates, {kept:,} kept")
    return wrong


def each_on_everything(cfg):
    """A report as first written: each filter run on every extracted page, its removals counted, and the funnel
    rows made by subtracting them in turn."""
    report = Report()
    docs = extract(read(cfg, report), cfg, report)
    model = LangId.train({lang: load_language(lang).split("\n\n")[:378] for lang in LANGUAGES})
    rules = QualityFilter({name: (low, high) for name, low, high in cfg.quality})
    order = sorted(docs)
    keys = {url: stable_hash(" ".join(docs[url].lower().split()).encode("utf8")) for url in order}
    exact = {url for i, url in enumerate(order) if keys[url] in {keys[u] for u in order[:i]}}
    rest = [url for url in order if url not in exact]
    near = {rest[i] for c in near_duplicates([docs[u] for u in rest], threshold=cfg.near) for i in c[1:]}
    removed = {"language": {u for u, t in docs.items() if model.predict(t)[0] not in cfg.languages},
               "quality": {u for u, t in docs.items() if not rules.keep(t)[0]}, "dedup": exact | near}
    n = len(docs)
    for stage, urls in removed.items():
        report.funnel.append({"stage": stage, "in": n, "out": n - len(urls), "removed": {"all": len(urls)}})
        n -= len(urls)
        report.fate.update({u: stage for u in urls if u not in report.fate})
    report.fate.update({u: "kept" for u in docs if u not in report.fate})
    return report


report = each_on_everything(PipelineConfig())
print(report.table())
print("conservation:", conserved(report) or "every page accounted for, once")
