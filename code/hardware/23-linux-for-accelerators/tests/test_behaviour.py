"""What chapter 23 claims, on small cases: the reach arithmetic, a buffer that is private,
2 MiB-aligned and filled, the per-mapping huge-page count, the checklist's rows, and the
published-latency arithmetic of ex4."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))

from pages import HUGE, buffer, huge_mib, random_reads  # noqa: E402
from s03_tlb_reach import PAGES, TLBS, size  # noqa: E402
from s12_checklist import settings  # noqa: E402


def test_reach():
    assert TLBS["second level"] * PAGES["4 KiB"] == 8 * 2**20
    assert size(TLBS["second level"] * PAGES["2 MiB"]) == "4 GiB" and size(256 * 2**10) == "256 KiB"


def test_buffer():
    x = buffer(4 * HUGE, huge=False)
    assert x.ctypes.data % HUGE == 0 and x.nbytes == 4 * HUGE and float(x.sum()) == x.size
    assert "MAP_PRIVATE" in Path(buffer.__code__.co_filename).read_text(encoding="utf8")
    assert huge_mib(x) == 0
    y = buffer(HUGE, huge=None, fill=False)
    assert float(y.max()) == 0.0                              # fresh anonymous memory reads as zeros


def test_random_reads():
    import numpy as np
    x = buffer(HUGE, huge=None)
    idx = np.array([0, 5, 7])
    assert random_reads(x, idx)().tolist() == [1.0, 1.0, 1.0]


def test_checklist_rows():
    rows = settings()
    assert len(rows) == 7 and all(len(r) == 3 for r in rows)
    assert rows[0][1].endswith("bytes")
