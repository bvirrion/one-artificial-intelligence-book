from collections import Counter
from dataclasses import dataclass

from lab.crawl import AGENT, allowed, iter_warc, make_mini_crawl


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


raw = read(PipelineConfig())
for name, n_in, removed, n_out in funnel:
    print(f"{name}: {n_in:,} in, {n_out:,} out; removed: {removed}; records that did not parse: {len(problems)}")
print("content types kept:", dict(Counter(kind.split(";")[0] for kind, _ in raw.values())))
