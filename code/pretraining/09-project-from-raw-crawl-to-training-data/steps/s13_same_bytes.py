import hashlib
import os
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass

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


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0  # which generated crawl
    pages: int = 4000
    languages: tuple[str, ...] = ("en",)  # the languages kept
    rules: tuple = (("chars", 200, None), ("repeated_lines", None, 0.3), ("digits", None, 0.1))  # chapter 4's
    margin: float = 0.8  # bits per character allowed above the median of the language's reference text
    near: float = 0.8  # the Jaccard similarity of word 5-grams above which two pages are near duplicates
    tokens_per_shard: int = 32_768


funnel, fate, problems = [], {}, []


def stage(name, docs, keep):
    """keep(url, x) -> (new x, "") to keep or (None, reason) to remove; one funnel row, one fate per removal."""
    out, removed = {}, Counter()
    for url, x in docs.items():
        new, reason = keep(url, x)
        if new is None:
            removed[reason] += 1
            fate[url] = f"{name}: {reason}"
        else:
            out[url] = new
    funnel.append((name, len(docs), dict(removed), len(out)))
    return out


def read(cfg):
    """Every response of the crawl, except robots.txt files, which are read and kept out; failed fetches and pages
    the robots file closes to our agent are removed. A record that does not parse is counted in `problems`."""
    records = list(iter_warc(make_mini_crawl(cfg.seed, cfg.pages), problems))
    robots = {r.url.split("/")[2]: r.body.decode("utf8", "replace") for r in records
              if r.status == 200 and r.url.endswith("/robots.txt")}
    responses = {r.url: r for r in records if r.status and not r.url.endswith("/robots.txt")}

    def keep(url, r):
        if r.status != 200:
            return None, f"status {r.status}"
        if not allowed(robots.get(url.split("/")[2], ""), AGENT, url):
            return None, "robots.txt"
        return (r.http.get("Content-Type", ""), r.body), ""

    return stage("read", responses, keep)


def decode(body):
    try:
        return body.decode("utf8")
    except UnicodeDecodeError:  # a page whose header says UTF-8 and whose bytes are Windows-1252
        return body.decode("cp1252", errors="replace")


def extract(raw):
    """Text of each page: HTML without the blocks a site repeats or that are mostly links, PDFs by columns;
    mojibake and invisible characters repaired, white space normalised. A page with no text left is removed."""
    blocks = {url: ex.html_blocks(decode(body)) for url, (kind, body) in raw.items() if "html" in kind}
    by_site = defaultdict(list)
    for url in sorted(blocks):
        by_site[url.split("/")[2]].append(blocks[url])
    repeated = {site: ex.repeated_blocks(pages) for site, pages in by_site.items()}

    def keep(url, page):
        kind, body = page
        if "pdf" in kind:
            text = ex.read_columns([s for s in ex.pdf_strings(body) if 40 < s[2] < 800])
        else:
            text = "\n".join(b.text for b in ex.drop_boilerplate(blocks[url], 0.5, repeated[url.split("/")[2]]))
        text = ex.normalise(ex.strip_invisible(ex.repair_mojibake(text)))
        return (text, "") if text else (None, "empty")

    return stage("extract", raw, keep)


model = LangId.train({lang: load_language(lang).split("\n\n")[:378] for lang in LANGUAGES})
CODE_LINE = re.compile(r"^\s*(def |class |import |from |return |for |if |#)|[=:]\s*$|\)$")


def language(docs, cfg):
    """Keep the pages the trigram classifier puts in one of the configured languages; the reason is its guess."""
    def keep(url, text):
        guess = model.predict(text)[0]
        return (text, "") if guess in cfg.languages else (None, guess)

    return stage("language", docs, keep)


def looks_like_code(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return sum(bool(CODE_LINE.search(line)) for line in lines) >= 0.3 * max(1, len(lines))


def quality(docs, cfg):
    """Chapter 4's rules, then the character model of the page's language; code is kept for its own stream."""
    rules = QualityFilter({name: (low, high) for name, low, high in cfg.rules})
    reference = {lang: load_language(lang).split("\n\n") for lang in cfg.languages}
    tables = {lang: CharNgram(4).train(p[:378]) for lang, p in reference.items()}
    if "en" in tables:
        tables["en"] = CharNgram(4).train(text for _, _, text in load_documents("base", "val"))
    limit = {lang: statistics.median(tables[lang].bits_per_char(t) for t in p[378:] if t) + cfg.margin
             for lang, p in reference.items()}

    def keep(url, text):
        ok, why = rules.keep(text)
        if not ok:
            return None, re.sub(r" [<>] .*", "", why)
        if looks_like_code(text):
            return text, ""
        lang = model.predict(text)[0]
        return (text, "") if tables[lang].bits_per_char(text) <= limit[lang] else (None, "perplexity")

    return stage("quality", docs, keep)


def dedup(docs, cfg):
    """Exact copies by a stable hash of the normalised text, then near duplicates; in each group, the page with
    the smallest URL is kept, so the choice does not depend on the order in which pages were read."""
    order, first, drop = sorted(docs), {}, {}  # the smallest URL of each group is kept, in every run
    for url in order:
        key = stable_hash(" ".join(docs[url].lower().split()).encode("utf8"))
        if key in first:
            drop[url] = "exact"
        else:
            first[key] = url
    rest = [url for url in order if url not in drop]
    for cluster in near_duplicates([docs[url] for url in rest], threshold=cfg.near):
        for i in cluster[1:]:  # clusters are sorted, so rest[cluster[0]] is the smallest URL
            drop[rest[i]] = "near"
    return stage("dedup", docs, lambda url, text: (None, drop[url]) if url in drop else (text, ""))


CONTACT = ("<NAME>", "<EMAIL>", "<PHONE>")
scrubbed = Counter()


def privacy(docs):
    """Pages with an evaluation's canary are removed; personal data is scrubbed, and the lines that held contact
    data are dropped, since once scrubbed they are templates; a page left empty is removed."""
    def keep(url, text):
        if CANARY in text:
            return None, "canary"
        clean = scrub(text)
        scrubbed.update({p: clean.count(p) for p in (*CONTACT, "<CARD>")})
        lines = [line for line in clean.split("\n") if not any(p in line for p in CONTACT)]
        scrubbed["lines dropped"] += clean.count("\n") + 1 - len(lines)
        return ("\n".join(lines), "") if lines else (None, "only contact data")

    return stage("privacy", docs, keep)


def shards(docs, cfg, root):
    """Two streams, code and prose, written in URL order to shards with a manifest; its SHA-256 names the data."""
    streams = sorted(("code" if looks_like_code(text) else "prose", url, text) for url, text in docs.items())
    manifest = write_shards(streams, root, cfg.tokens_per_shard, load_tokenizer())
    funnel.append(("shards", len(docs), {}, len(docs)))
    return manifest, hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()


if os.environ.get("PIPELINE_RUN"):  # one run, in a process of its own
    cfg = PipelineConfig()
    docs = privacy(dedup(quality(language(extract(read(cfg)), cfg), cfg), cfg))
    manifest, digest = shards(docs, cfg, cache_dir() / "pretraining-09" / f"run-{os.environ['PIPELINE_RUN']}")
    print(digest, hashlib.sha256("\n".join(sorted(docs)).encode()).hexdigest())
else:
    for seed in ("1", "2"):
        env = dict(os.environ, PIPELINE_RUN=seed, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, check=True).stdout
        digest, kept = out.split()
        print(f"PYTHONHASHSEED={seed}: manifest {digest[:16]}, the URLs kept {kept[:16]}")
