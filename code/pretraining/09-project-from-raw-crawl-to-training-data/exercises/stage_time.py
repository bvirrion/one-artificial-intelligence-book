"""Exercise 8: the time of each stage of the pipeline, on crawls of 1,000, 2,000 and 4,000 pages. A stage's time runs
from the end of the previous stage to its own funnel row, so it includes the models it trains."""
import time
import zlib

import lab.pipeline
from lab.crawl import iter_warc, make_mini_crawl
from lab.pipeline import STAGES, PipelineConfig, run_pipeline


class Timed(list):
    """A funnel that notes the time of each row it receives."""

    def append(self, row):
        row["seconds"] = time.perf_counter()
        super().append(row)


REPORT = lab.pipeline.Report
print(f"{'pages':>6}" + "".join(f"{s:>10}" for s in STAGES) + f"{'total':>8}  (seconds)")
for pages in (1000, 2000, 4000):
    make_mini_crawl(0, pages)  # generate the crawl first: its time is not the pipeline's
    report = REPORT(funnel=Timed())
    lab.pipeline.Report = lambda r=report: r  # run_pipeline makes its report through this name
    start = time.perf_counter()
    run_pipeline(PipelineConfig(pages=pages, out="pretraining-09/exercise"))
    ends = [start] + [row["seconds"] for row in report.funnel]
    spans = "".join(f"{b - a:10.1f}" for a, b in zip(ends, ends[1:], strict=False))
    print(f"{pages:6,d}{spans}{ends[-1] - start:8.1f}")


def members(data, block=1 << 16):
    """The gzip members of a WARC file, counted, feeding each decompressor one block at a time."""
    at, n = 0, 0
    while at < len(data):
        d, pos = zlib.decompressobj(31), at
        while not d.eof:
            end = min(pos + block, len(data))
            d.decompress(data[pos:end])
            pos = end
        at, n = pos - len(d.unused_data), n + 1
    return n


print(f"{'pages':>6}{'records':>9}{'iter_warc':>11}{'by blocks':>11}  (seconds)")
for pages in (1000, 2000, 4000):
    path = make_mini_crawl(0, pages)
    start = time.perf_counter()
    n = sum(1 for _ in iter_warc(path, []))
    middle = time.perf_counter()
    assert members(path.read_bytes()) == n
    print(f"{pages:6,d}{n:9,d}{middle - start:11.2f}{time.perf_counter() - middle:11.2f}")
