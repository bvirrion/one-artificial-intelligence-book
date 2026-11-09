"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output. The
measured steps (see steps/MEASURED.txt) are checked for their shape only."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/distributed/19-observability.tex").read_text(encoding="utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("17.9 gigabytes a day", "s01_print", "17.9 GB a day"),
    ("The gauge says 4.06 milliseconds", "s04_metrics", "gauge 4.06 ms"),
    ("at most 5 milliseconds (it is 4.49)", "s04_metrics", "p50: the histogram says at most 5 ms; the exact value is 4.49"),
    ("at most 30 (it is 21.07)", "s04_metrics", "p99: the histogram says at most 30 ms; the exact value is 21.07"),
    ("between 208.7 and 211.4", "s06_mean_hides", "  40   208.7"),
    ("between 208.7 and 211.4", "s06_mean_hides", "  49   211.4"),
    ("between 210.9 and 212.0", "s06_mean_hides", "  50   212.0"),
    ("between 210.9 and 212.0", "s06_mean_hides", "  80   210.9"),
    ("their mean, 291.6", "s07_mean_of_p99", "mean of the workers' p99s    291.6 ms"),
    ("900 milliseconds", "s07_mean_of_p99", "p99 of all values pooled     900.0 ms"),
    ("in the bucket from 900 to 1\\,200 milliseconds", "s07_mean_of_p99", "at most 1200 ms; p95 at most 275 ms"),
    ("20\\,000 series and 2.8 gigabytes a day", "s08_cardinality", "20,000 series           2.8 GB a day"),
    ("41 billion a day", "s08_cardinality", "41,142,857,143 series"),
    ("some 171 times an hour", "s13_sampling", "the slow worker is slow about 171 times"),
    ("0.82 at one in 100, which keeps 171\\,430", "s13_sampling", "1 in     100            0.820"),
    ("and 0.158 at one in 1\\,000", "s13_sampling", "1 in   1,000            0.158"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_the_slow_worker_is_the_max_from_step_50():
    rows = [ln.split() for ln in (OUT / "s06_mean_hides.txt").read_text().splitlines()[2:]]
    for step, *_, top, who in rows:
        assert (who == "617") == (int(step) >= 50) and (float(top) > 800) == (int(step) >= 50)


def test_measured_shapes():
    torn = (OUT / "s03_torn.txt").read_text()
    assert "O_APPEND, one write       1200 intact lines of 1200 written" in torn
    gather = (OUT / "s05_gather.txt").read_text()
    assert all(f"rank {r}: failed: " in gather for r in range(4))
    assert "shape '[1]' is invalid for input of size 9344" in gather
    skew = (OUT / "s11_skew.txt").read_text()
    assert ": 0 of 200" in skew.splitlines()[1]
    fixed = (OUT / "s12_offset.txt").read_text()
    est = float(re.search(r"ahead by ([\d.]+) ms, give or take ([\d.]+)", fixed).group(1))
    bound = float(re.search(r"give or take ([\d.]+)", fixed).group(1))
    assert abs(est - 20) <= bound and "after the correction: 0 of 200" in fixed
    timeline = (OUT / "s10_timeline.txt").read_text()
    starts = {int(m[0]): float(m[1]) for m in re.findall(r"rank (\d).*all-reduce\s+([\d.]+)-", timeline)}
    assert f"the last rank into the all-reduce: {max(starts, key=starts.get)}" in timeline
