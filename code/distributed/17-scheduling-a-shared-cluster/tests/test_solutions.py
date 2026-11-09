"""The numbers the solutions and the weekend problem quote, recomputed by the exercise scripts."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]


def plain(path):
    """A chapter file's text with the term links unwrapped and the white space normalised."""
    return " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", (ROOT / path).read_text(encoding="utf8")).split())


SOL = plain("parts/distributed/solutions/17-scheduling-a-shared-cluster.tex")
TEX = plain("parts/distributed/17-scheduling-a-shared-cluster.tex")


def script(name):
    return subprocess.run([sys.executable, name], cwd=HERE / "exercises", capture_output=True, text=True, check=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1"}, timeout=900).stdout


def test_backlog():
    text = script("backlog.py")
    assert "fifo      mean wait by third of the arrivals:  27.2 h,  83.0 h,  90.1 h" in text
    assert "waiting at the last arrival:  5186 slot-h,   81 h of the whole machine" in text
    assert "backfill  mean wait by third of the arrivals:   4.6 h,   4.2 h,   3.8 h" in text
    assert "27.2 hours for the first third of the arrivals, 83.0 for the second and 90.1" in SOL
    assert "5\\,186 slot-hours of work are still waiting, 81 hours" in SOL and "4.6, 4.2 and 3.8 hours" in SOL
    assert round(5186 / (64 * 1135.4655), 2) == 0.07 and "7~per cent of the 72\\,670 slot-hours" in SOL
    assert "the wait tripling" in TEX and 90.1 / 27.2 > 3


def test_halflife():
    text = script("halflife.py")
    for h, a, c in (("1 h", "1.5", "14.5"), ("1 d", "1.2", "15.9"), ("7 d", "1.0", "15.1"), ("30 d", "1.0", "15.1")):
        assert re.search(rf"half-life\s+{h}: a\s+{a} h, b\s+[\d.]+ h, c\s+{c} h", text)
    assert "waits 1.5, 1.2, 1.0 and 1.0 hours and team \\texttt{c} 14.5, 15.9, 15.1 and 15.1" in SOL


def test_young():
    text = script("young.py")
    sums = [int(s) for s in re.findall(r"= +(\d+) slot-h", text)]
    assert sums == [11427, 6665, 5203, 5613, 8525] and min(sums) == sums[2]
    assert "11\\,427 every 15 minutes, 6\\,665 every 30, 5\\,203 every 1.08 hours, 5\\,613 every 2 hours and 8\\,525" in SOL
    between = [float(b) for b in re.findall(r"([\d.]+) h between stops", text)]
    assert min(between) == 11.9 and max(between) == 14.2 and "from 11.9 to 14.2 hours" in SOL
    assert round((2 * 0.05 * 13.0) ** 0.5, 2) == 1.14 and "the interval would be 1.14 hours" in SOL
    assert "useful 85.5%" in text and "useful 84.3%" in text and "85.5~per cent every 2 hours against 84.3" in SOL


def test_drf_lie():
    text = script("drf_lie.py")
    assert "A first on ties: A gets 1 task of (9, 18), so 4 real tasks; B gets 0" in text
    assert "B first on ties: A gets 0 task of (9, 18), so 0 real tasks; B gets 3" in text
    assert "$\\min(9/1, 18/4) = 4$ real tasks" in SOL and "B goes on to three tasks while A runs none" in SOL


def test_placement():
    text = script("placement.py")
    assert "best   16-32 wait  28.4 h, against first fit  -1.2 +- 0.5 h, worse in 7 of 20" in text
    assert "spread 16-32 wait  32.7 h, against first fit  +3.1 +- 0.7 h, worse in 17 of 20" in text
    assert "by 1.2 hours of the large jobs' wait, with a standard error of 0.5, and is worse in 7 seeds of 20" in SOL
    assert "3.1 hours with a standard error of 0.7, in 17 seeds of 20" in SOL
    assert "saves 1.2 hours of the large jobs' wait, with a standard error of 0.5" in TEX
    sd = 0.5 * 20**0.5
    assert round(sd, 1) == 2.2 and round((3 * sd / 1.2) ** 2) == 31 and "for about 31 seeds" in SOL
    assert round((3 * 0.45 * 20**0.5 / 1.2) ** 2) == 25 and round((3 * 0.55 * 20**0.5 / 1.2) ** 2) == 38


def test_conservative():
    text = script("conservative.py")
    assert "EASY          mean wait   4.2 h, 1 slot   1.9 h, 16-32  13.3 h, longest 16-32  2.7 d" in text
    assert "conservative  mean wait   5.9 h, 1 slot   4.4 h, 16-32  11.8 h, longest 16-32  2.6 d" in text
    assert "EASY gives a mean wait of 4.2 hours, 1.9 for single-slot jobs and 13.3" in SOL
    assert "conservative backfill 5.9, 4.4 and 11.8" in SOL and "2.6 days against 2.7" in SOL


def test_fragloss():
    text = script("fragloss.py")
    rows = {int(r[0]): r[1:] for r in (line.split() for line in text.splitlines()[1:6])}
    assert [rows[k][0] for k in (2, 4, 8, 16, 32)] == ["0.210", "0.375", "0.607", "0.843", "0.972"]
    assert [rows[k][1] for k in (2, 4, 8, 16, 32)] == ["0.210", "0.374", "0.606", "0.842", "0.973"]
    assert (rows[2][2], rows[2][3], rows[4][2], rows[4][3], rows[8][2], rows[8][3]) == (
        "0.226", "0.097", "0.467", "0.067", "1.000", "0.000")
    assert "the formula gives 0.210, 0.375, 0.607, 0.843 and 0.972, and the simulation 0.210, 0.374, 0.606, 0.842" in SOL
    assert "0.226 and 0.097 for $k = 2$, 0.467 and 0.067 for 4" in SOL
    assert "spread 9.4%, first 4.1%, best 3.4%" in text
    assert "9.4~per cent of the time under spread, 4.1 under first fit and 3.4 under best fit" in SOL


def test_interview_numbers_match_the_chapter():
    assert "96~per cent allocated and 56~per cent useful" in SOL
    assert "from 88 to 67~per cent while the allocation rate rose from 88 to 94" in SOL
