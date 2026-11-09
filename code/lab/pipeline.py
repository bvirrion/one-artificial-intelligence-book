"""From a generated crawl to training shards (Book 6 ch. 9): the stages of Part I in one function, a funnel report
whose numbers add up, and a data manifest whose hash is the same on every run.

Stages, in order: read (WARC records; robots.txt; failed fetches; a truncated record is counted, not fatal),
extract (HTML blocks without boilerplate, PDFs by columns, mojibake and invisible characters repaired), language
(the lab's trigram classifier; keep the configured languages), quality (threshold rules, then a character
model of each kept language; code goes to its own stream), dedup (exact, then near
duplicates; the copy kept is the one with the smallest URL, so the choice never depends on the order of reading),
privacy (pages with the canary dropped; personal data scrubbed; contact paragraphs dropped) and shards (one stream
for prose and one for code, written by lab.shards). Each document leaves the funnel at most once, at the first stage
that removes it, with a reason; `Report.fate` says where every URL went.

The canary check runs on the extracted text, where a site's repeated-block rule removes a canary line that every
quiz page of the site repeats; on the generated crawl the quality stage removes those pages first (ch. 9, mutants).

Every number this pipeline produces is measured on generated data. Frozen once Book 6 ch. 9 captured its outputs.
Add, never change.
"""
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import lab.extract as ex
from lab.chat import load_tokenizer
from lab.corpus import LANGUAGES, load_documents, load_language
from lab.crawl import AGENT, CANARY, allowed, iter_warc, make_mini_crawl
from lab.dedup import near_duplicates, stable_hash
from lab.langid import LangId
from lab.privacy import scrub
from lab.quality import CharNgram, QualityFilter
from lab.runcache import cache_dir
from lab.shards import write_shards

STAGES = ("read", "extract", "language", "quality", "dedup", "privacy", "shards")
CODE_LINE = re.compile(r"^\s*(def |class |import |from |return |for |if |#)|[=:]\s*$|\)$")
PLACEHOLDERS = ("<NAME>", "<EMAIL>", "<PHONE>", "<CARD>")


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0  # which generated crawl
    pages: int = 4000
    warc: str = ""  # read this file in place of the generated crawl's, e.g. a copy cut short
    languages: tuple[str, ...] = ("en",)
    quality: tuple[tuple[str, float | None, float | None], ...] = (
        ("chars", 200, None), ("repeated_lines", None, 0.3), ("digits", None, 0.1))
    perplexity_margin: float = 0.8  # bits per character above the median of the language's reference text
    near: float = 0.8  # Jaccard threshold of near duplicates
    tokens_per_shard: int = 32_768
    out: str = "pipeline"  # a directory under the lab cache
    skip: tuple[str, ...] = ()  # stages to leave out, for mutant tests


@dataclass
class Report:
    funnel: list[dict] = field(default_factory=list)  # per stage: name, in, out, removed by reason
    fate: dict[str, str] = field(default_factory=dict)  # URL -> "kept" or "stage: reason"
    problems: list = field(default_factory=list)  # (offset, reason) of records that could not be read
    repairs: Counter = field(default_factory=Counter)
    scrubbed: Counter = field(default_factory=Counter)
    tokens: dict[str, int] = field(default_factory=dict)  # by stream
    shards: int = 0
    manifest_hash: str = ""
    texts: dict[str, str] = field(default_factory=dict, repr=False)  # URL -> the text written to the shards

    def table(self) -> str:
        lines = [f"{'stage':<10}{'in':>7}{'removed':>9}{'out':>7}  reasons"]
        for s in self.funnel:
            reasons = ", ".join(f"{k} {v}" for k, v in sorted(s["removed"].items(), key=lambda kv: (-kv[1], kv[0])))
            lines.append(f"{s['stage']:<10}{s['in']:7,d}{sum(s['removed'].values()):9,d}{s['out']:7,d}  {reasons}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps({"funnel": self.funnel, "problems": len(self.problems), "repairs": dict(self.repairs),
                           "scrubbed": dict(self.scrubbed), "tokens": self.tokens, "shards": self.shards,
                           "manifest_hash": self.manifest_hash}, indent=1, sort_keys=True)


def decode(body: bytes) -> str:
    try:
        return body.decode("utf8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


def looks_like_code(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    return sum(bool(CODE_LINE.search(line)) for line in lines) >= 0.3 * max(1, len(lines))


def _stage(report, name, docs, keep):
    """Run keep(url, text) -> (text or None, reason) over docs; record the funnel row and the fate of each removal."""
    out, removed = {}, Counter()
    for url, text in docs.items():
        new, reason = keep(url, text)
        if new is None:
            removed[reason] += 1
            report.fate[url] = f"{name}: {reason}"
        else:
            out[url] = new
    report.funnel.append({"stage": name, "in": len(docs), "out": len(out), "removed": dict(removed)})
    return out


def read(cfg: PipelineConfig, report: Report) -> dict[str, tuple[str, bytes]]:
    """URL -> (content type, body) of the pages to process: robots.txt files are read and kept out; failed fetches
    and pages the robots file closes to our agent are removed; a record that does not parse is counted."""
    records = list(iter_warc(cfg.warc or make_mini_crawl(cfg.seed, cfg.pages), report.problems))
    robots = {r.url.split("/")[2]: r.body.decode("utf8", "replace") for r in records
              if r.status == 200 and r.url.endswith("/robots.txt")}
    pages, removed = {}, Counter()
    responses = [r for r in records if r.status and not r.url.endswith("/robots.txt")]
    for r in responses:
        host = r.url.split("/")[2]
        if r.status != 200:
            reason = f"status {r.status}"
        elif "read" not in cfg.skip and not allowed(robots.get(host, ""), AGENT, r.url):
            reason = "robots.txt"
        else:
            pages[r.url] = (r.http.get("Content-Type", ""), r.body)
            continue
        removed[reason] += 1
        report.fate[r.url] = f"read: {reason}"
    report.funnel.append({"stage": "read", "in": len(responses), "out": len(pages), "removed": dict(removed)})
    return pages


def extract(raw: dict[str, tuple[str, bytes]], cfg: PipelineConfig, report: Report) -> dict[str, str]:
    """URL -> text: HTML without the blocks repeated across a site or dense with links; PDFs read by columns."""
    blocks = {url: ex.html_blocks(decode(body)) for url, (kind, body) in raw.items() if "html" in kind}
    by_site = defaultdict(list)
    for url in sorted(blocks):
        by_site[url.split("/")[2]].append(blocks[url])
    repeated = {site: ex.repeated_blocks(pages) for site, pages in by_site.items()}

    def keep(url, _):
        kind, body = raw[url]
        if "pdf" in kind:
            text = ex.read_columns([s for s in ex.pdf_strings(body) if 40 < s[2] < 800])
        elif "html" in kind:
            if "extract" in cfg.skip:
                text = "\n".join(b.text for b in blocks[url])
            else:
                text = "\n".join(b.text for b in ex.drop_boilerplate(blocks[url], 0.5, repeated[url.split("/")[2]]))
        else:
            return None, f"type {kind.split(';')[0]}"
        fixed = text if "extract" in cfg.skip else ex.strip_invisible(ex.repair_mojibake(text))
        report.repairs["mojibake or invisible"] += fixed != text
        fixed = ex.normalise(fixed)
        return (fixed, "") if fixed else (None, "empty")

    return _stage(report, "extract", {url: "" for url in raw}, keep)


def run_pipeline(cfg: PipelineConfig | None = None) -> Report:
    """Run every stage on the crawl of cfg.seed and write the shards and manifest under the lab cache."""
    cfg = cfg or PipelineConfig()
    report = Report()
    docs = extract(read(cfg, report), cfg, report)

    model = LangId.train({lang: load_language(lang).split("\n\n")[:378] for lang in LANGUAGES})
    docs = _stage(report, "language", docs, lambda url, t: (
        (t, "") if "language" in cfg.skip or model.predict(t)[0] in cfg.languages
        else (None, model.predict(t)[0])))

    rules = QualityFilter({name: (low, high) for name, low, high in cfg.quality})
    reference = {lang: load_language(lang).split("\n\n") for lang in cfg.languages}
    tables = {lang: CharNgram(4).train(p[:378]) for lang, p in reference.items()}
    if "en" in tables:
        tables["en"] = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
    limit = {lang: statistics.median(tables[lang].bits_per_char(t) for t in p[378:] if t) + cfg.perplexity_margin
             for lang, p in reference.items()}

    def quality(url, t):
        """Cheap rules first; code goes to its own stream unfiltered; then the character model of the language."""
        if "quality" in cfg.skip:
            return t, ""
        ok, why = rules.keep(t)
        if not ok:
            return None, re.sub(r" [<>] .*", "", why)
        if looks_like_code(t):
            return t, ""
        lang = model.predict(t)[0]
        if lang not in tables:  # only when the language stage is left out: no model to judge it by
            return t, ""
        return (t, "") if tables[lang].bits_per_char(t) <= limit[lang] else (None, "perplexity")

    docs = _stage(report, "quality", docs, quality)

    order = sorted(docs)  # the copy kept is the smallest URL, whatever the order of reading
    drop = {}
    if "dedup" not in cfg.skip:
        first = {}
        for url in order:
            key = stable_hash(" ".join(docs[url].lower().split()).encode("utf8"))
            if key in first:
                drop[url] = "exact"
            else:
                first[key] = url
        rest = [url for url in order if url not in drop]
        for cluster in near_duplicates([docs[u] for u in rest], threshold=cfg.near):
            for i in sorted(cluster)[1:]:
                drop[rest[i]] = "near"
    docs = _stage(report, "dedup", docs, lambda url, t: (None, drop[url]) if url in drop else (t, ""))

    def privacy(url, t):
        if "privacy" in cfg.skip:
            return t, ""
        if CANARY in t:
            return None, "canary"
        clean = scrub(t)
        for p in PLACEHOLDERS:
            report.scrubbed[p] += clean.count(p)
        kept = "\n".join(line for line in clean.split("\n") if not any(p in line for p in PLACEHOLDERS[:3]))
        return (kept, "") if kept.strip() else (None, "only contact data")

    docs = _stage(report, "privacy", docs, privacy)

    tok = load_tokenizer()
    streams = [("code" if looks_like_code(docs[url]) else "prose", url, docs[url]) for url in sorted(docs)]
    root = cache_dir() / cfg.out  # a rerun writes the same names; the manifest lists the files that count
    manifest = write_shards(sorted(streams), root, cfg.tokens_per_shard, tok)
    report.funnel.append({"stage": "shards", "in": len(docs), "out": len(docs), "removed": {}})
    for url in docs:
        report.fate[url] = "kept"
    report.texts = docs
    report.tokens = manifest.domains()
    report.shards = len(manifest.shards)
    report.manifest_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
    return report


if __name__ == "__main__":
    import sys

    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    pages = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    r = run_pipeline(PipelineConfig(seed=seed, pages=pages, out=f"pipeline-s{seed}-p{pages}"))
    print(r.table())
    print(f"tokens by stream: {r.tokens}; {r.shards} shards; manifest sha256 {r.manifest_hash[:16]}")
