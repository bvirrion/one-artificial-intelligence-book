"""Every numerical answer in the solutions file, recomputed; the exercise runs are `reference` tests."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/pretraining/solutions/09-project-from-raw-crawl-to-training-data.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off


def test_funnel_shares():
    removed = {"read": 702, "extract": 113, "language": 285, "quality": 462, "dedup": 349}
    total = sum(removed.values())
    assert total == 1911 and 4000 - total == 2089 and round(100 * 2089 / 4000, 1) == 52.2
    shares = {k: round(100 * v / total, 1) for k, v in removed.items()}
    assert shares == {"read": 36.7, "extract": 5.9, "language": 14.9, "quality": 24.2, "dedup": 18.3}
    for stage, n in removed.items():
        assert f"{n}, {shares[stage]}\\,\\%" in SOL.replace("702 of them,", "702,"), stage
    assert round(1969 / 25) == 79 and "One page in eighty" in SOL


def test_the_pipeline_review():
    rows = {"read": (50.0, 6.1, 43.9), "extract": (43.9, 1.4, 42.5), "language": (42.5, 9.8, 32.7),
            "quality": (32.7, 11.3, 21.4), "dedup": (22.1, 8.6, 13.5)}
    assert all(round(i - r - o, 6) == 0 for i, r, o in rows.values())
    assert round(5.2 + 0.9, 6) == 6.1 and round(7.9 + 3.6, 6) == 11.5 and round(2.1 + 6.5, 6) == 8.6
    assert round(22.1 - 21.4, 6) == 0.7 and "0.7 million documents" in SOL
    assert round(41e9 / 13.5e6) == 3037 and "= 3\\,037$ tokens per document" in SOL
    assert round(2152353 / 2089) == 1030 and 253 + 253 + 80 == 586 and 622 + 40 + 40 == 702
    assert round(82e9 / 11940 / 1e6, 2) == 6.87 and round(41e9 / 11940 / 1e6, 1) == 3.4
    assert round(100 * (4000 - 2089) / 4000, 1) == 47.8 and "47.8\\,\\% removed" in SOL


def test_weights_and_times():
    books, prose, code = 3710719, 99009, 194676
    total = books + prose + code
    assert [round(x / total, 3) for x in (books, prose, code)] == [0.927, 0.025, 0.049]
    assert round(0.45 * 2048000 / prose, 1) == 9.3 and round(4 * prose / 2048000, 3) == 0.193
    assert round(0.45 * prose / 1932014, 3) == 0.023 and 195 + 1618 == 1813 and 1923 - 1789 == 134
    assert round(((25.0 - 1.8) - (10.5 - 0.5)) / 2000 * 1e3, 1) == 6.6 and round(6.6e-3 * 1e9 / 3600, -1) == 1830
    files = 1e9 / 4000 * 7573875 / 1e9
    assert round(1e9 / 7573875) == 132 and round(2.67 * 132**2 / 3600) == 13 and round(files, -2) == 1900
    assert round(files * 2.67 * 132**2 / 3600, -3) == 24000 and round(1e9 / 7573875 * files * 0.15 / 3600) == 10
    for phrase in ("0.927, 0.025 and 0.049", "= 0.193", "= 0.023", "6.6$\\,ms per page", "1\\,830 CPU-hours",
                   "about 24\\,000 CPU-hours", "about ten CPU-hours"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_exercise_runs():
    out = run("fates.py")
    assert "English articles lost: 25" in out
    assert "{'quality: perplexity': 20, 'dedup: near': 2, 'quality: repeated_lines': 2, 'quality: digits': 1}" in out
    assert "{'math': 12, 'code': 5, 'physics': 3, 'physics-biology': 2, 'chemistry': 2, 'earth': 1}" in out
    out = run("second_mutants.py")
    assert "none: 2,089 pages kept, 226 of them copies; 0 lines with a contact placeholder; acceptance test: passes" in out
    assert "dedup keeps the largest URL: 2,089 pages kept, 248 of them copies; 0 lines" in out
    assert "privacy keeps contact lines: 2,089 pages kept, 226 of them copies; 256 lines with a contact placeholder;" \
        " acceptance test: passes" in out
    out = run("cross_dedup.py")
    assert "'0.8-0.9': 195, '0.9-1.0': 1618}" in out
    assert "prose: 1,923 pages, 1,932,014 tokens; after dropping what the books contain: 134 pages, 99,009 tokens (5.1%)" in out
    assert "code: 166 pages, 218,250 tokens; after dropping what the books contain: 142 pages, 194,676 tokens (89.2%)" in out
    assert "books: 1,220 documents, 3,710,719 tokens" in out
    assert "mean share of their shingles in the web text 0.041; half or more: 4" in out
    out = run("stage_time.py")  # times vary on a shared machine; the record counts and the reader's agreement do not
    assert " 4,000    4,279" in out


@pytest.mark.reference
def test_margins():
    out = run("margins.py")
    for row in ("seed 0      0.4         0.897          0.089  none", "seed 0      0.8         0.854          0.015  none",
                "seed 0      1.2         0.837          0.005  none", "seed 1      0.4         0.884          0.083  none",
                "seed 1      0.8         0.839          0.013  none",
                "seed 1      1.2         0.832          0.005  canary: removed 58 of 59, needs 100%"):
        assert row in out, row


def run(script):
    return subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                          check=True).stdout
