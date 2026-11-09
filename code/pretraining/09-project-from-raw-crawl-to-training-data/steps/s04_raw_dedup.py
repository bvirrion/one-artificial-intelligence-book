from collections import Counter, defaultdict
from dataclasses import dataclass

import lab.extract as ex
from lab.crawl import AGENT, allowed, iter_warc, make_mini_crawl
from lab.dedup import near_duplicates, stable_hash


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0  # which generated crawl
    pages: int = 4000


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


def duplicates(texts):
    """Exact copies by a stable hash, then near duplicates at Jaccard 0.8 among the rest: the pages one would drop."""
    first, exact = set(), 0
    for t in texts:
        key = stable_hash(" ".join(t.lower().split()).encode("utf8"))
        exact += key in first
        first.add(key)
    rest = list({stable_hash(" ".join(t.lower().split()).encode("utf8")): t for t in texts}.values())
    return exact, sum(len(c) - 1 for c in near_duplicates(rest))


raw = read(PipelineConfig())
html = [decode(body) for kind, body in raw.values() if "html" in kind]
print("on the HTML as fetched: {} exact copies, {} near duplicates".format(*duplicates(html)))
docs = extract(raw)
print("on the extracted text:  {} exact copies, {} near duplicates".format(*duplicates(list(docs.values()))))
