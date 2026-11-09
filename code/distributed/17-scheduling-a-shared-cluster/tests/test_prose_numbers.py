"""Each number the chapter's prose quotes from a run: the phrase is in the text, and the number is in the output; and the
comparison of s13 keeps its signs under two other sets of seeds."""
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = (ROOT / "parts/distributed/17-scheduling-a-shared-cluster.tex").read_text(encoding="utf8")
TEX = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())
OUT = HERE / "outputs"

CLAIMS = [
    ("96~per cent of them are allocated", "s11_utilisation", "allocation rate 96%"),
    ("42~per cent of what was allocated did no useful work", "s11_utilisation", "working 58%"),
    ("still waiting after 28 days", "s06_priorities", "big job still waiting on day 30"),
    ("40 free accelerators could not start a job that needed 32", "s10_fragment", "40 in all; a job of 32 fits: False"),
    ("hold an eighth of the work", "s02_workload", "    1   1528           50.9%                 12.1%"),
    ("nearly a third of the work", "s02_workload", "   32    148            4.9%                 31.7%"),
    ("a median of 2.1 hours, a mean of 5.0 and a longest of 164", "s02_workload", "median 2.1, mean 5.0, 99th percentile 47, longest 164"),
    ("82~per cent of the machine is allocated", "s03_fifo", "allocated 82%"),
    ("it waits 69.2 hours, a single-slot job 65.7", "s03_fifo", "1  65.7 h 2-8  67.4 h 16-32  69.2 h"),
    ("The mean wait falls from 66.7 hours to 3.4", "s04_backfill", "greedy   wait   3.4 h"),
    ("Backfill's mean wait, 4.2 hours", "s04_backfill", "backfill wait   4.2 h"),
    ("its large jobs wait 13.3 hours instead of 23.6", "s04_backfill", "16-32  13.3 h"),
    ("from 5.0 days to 2.7", "s04_backfill", "longest large  2.7 d"),
    ("the same 87~per cent for both", "s04_backfill", "allocated 87%"),
    ("the mean wait falls from 4.2 to 3.4 hours", "s05_bad_estimates", "limits x4            mean wait   3.4 h"),
    ("wait 15.6 hours instead of 13.3", "s05_bad_estimates", "large jobs  15.6 h"),
    ("the mean wait goes to 33.2 hours", "s05_bad_estimates", "the 7-day cap mean wait  33.2 h"),
    ("starts it by luck on day 15.7, age on day 5.9", "s06_priorities", "big job started on day 15.7"),
    ("starts on day 5.9", "s06_priorities", "big job started on day 5.9; prod mean wait 5.1 h"),
    ("\\texttt{a} waits 1.0 hour instead of 13.6", "s07_fair_share", "a: used  15%, wait  13.6 h"),
    ("\\texttt{a} waits 1.0 hour instead of 13.6", "s07_fair_share", "a: used  16%, wait   1.0 h"),
    ("waits 15.1 instead of 14.0", "s07_fair_share", "c: used  67%, wait  14.0 h"),
    ("DRF gives A three tasks and B two", "s12_drf", "A: 3 tasks, 3 CPUs and 12 GB"),
    ("a dominant share of two thirds", "s12_drf", "dominant share 0.667"),
    ("runs four real tasks in it", "s12_drf", "its best lie (9, 18) runs 4 real tasks"),
    ("the best of 162 lies gives A exactly what honesty gives", "s12_drf", "the best of 162 lies runs 3.00, 3.00 honestly"),
    ("wait 0.1 hour instead of 1.6", "s08_preempt", "wait prod  1.6 h"),
    ("it rises from 88 to 94~per cent", "s08_preempt", "preemption      allocated 94%, useful 67%"),
    ("1\\,223 stops threw away 23\\,172 slot-hours", "s08_preempt", "lost  23172 slot-h in 1223 stops"),
    ("the other jobs' mean wait went from 7.6 hours to 48.0", "s08_preempt", "res  48.0 h"),
    ("run 11.7 hours between stops", "s09_save_window", "res jobs run 11.7 h between stops"),
    ("= 1.08$ hours", "s09_save_window", "Young's interval 1.08 h"),
    ("falls from 23\\,172 slot-hours to 2\\,558", "s09_save_window", "lost   2558 slot-h"),
    ("it falls to 254", "s09_save_window", "lost    254 slot-h"),
    ("The useful share, 85~per cent", "s09_save_window", "allocated 88%, useful 85%"),
    ("from 13.3 hours to 20--23", "s10_fragment", "spread     allocated 87%, wait of 16-32 slots  23.1 h"),
    ("94 of 1\\,135", "s10_fragment", "head blocked by fragments    94 h of 1135"),
    ("59 or 66", "s10_fragment", "first fit  allocated 87%, wait of 16-32 slots  20.2 h, head blocked by fragments    59 h"),
    ("10~per cent waited for data, 4~per cent sat in notebooks", "s11_utilisation", "stalled on data 10%, idle in sessions 4%"),
    ("28~per cent was work thrown away", "s11_utilisation", "lost to stops 28%"),
    ("96~per cent allocated, 56~per cent useful", "s11_utilisation", "useful utilisation 56%"),
    ("useful utilisation falls by 12.1 points, with a standard error of 0.7", "s13_compare", "useful -12.1 +- 0.7"),
    ("the large jobs wait 70.3 hours longer", "s13_compare", "16-32  +70.3 +- 5.1 h"),
    ("costs 2.4 points and 17.0 hours", "s13_compare", "useful  -2.4 +- 0.2, 16-32  +17.0"),
    ("the save on stop, 1.2 points and 6.7 hours", "s13_compare", "useful  -1.2 +- 0.2, 16-32   +6.7"),
    ("Removing preemption gains 0.4 points", "s13_compare", "useful  +0.4 +- 0.1"),
]


@pytest.mark.parametrize("phrase,step,printed", CLAIMS)
def test_claim(phrase, step, printed):
    assert phrase in TEX, f"prose no longer says: {phrase}"
    assert printed in (OUT / f"{step}.txt").read_text(encoding="utf8"), f"{step} no longer prints: {printed}"


def test_differences_computed_in_the_prose():
    out = (OUT / "s13_compare.txt").read_text(encoding="utf8")
    prod = {name: float(m) for name, m in re.findall(r"^(full|no preemption)\s+[\d.]+\s+([\d.]+)", out, re.M)}
    assert round(prod["no preemption"] - prod["full"], 1) == 1.4 and "costs the production jobs 1.4 hours" in TEX
    s06 = (OUT / "s06_priorities.txt").read_text(encoding="utf8")
    waits = [float(w) for w in re.findall(r"prod mean wait ([\d.]+) h", s06)]
    assert round(waits[2] - waits[1], 1) == 1.2 and "a cost of 1.2 hours more mean wait" in TEX


def test_young_formula_as_printed():
    assert round((2 * 0.05 * 11.7) ** 0.5, 2) == 1.08


def test_simulator_size():
    lines = len((ROOT / "code/lab/schedsim.py").read_text().splitlines())
    assert 350 <= lines <= 450 and "this loop grown to about 400 lines" in TEX


@pytest.mark.reference
@pytest.mark.parametrize("seeds", [range(20, 40), range(40, 60)])
def test_the_comparison_keeps_its_signs_under_other_seeds(seeds, monkeypatch, capsys):
    """s13 again on other seeds: backfill, packing and the save on stop each help useful utilisation, and turning
    preemption off costs the production jobs."""
    source = (HERE / "steps/s13_compare.py").read_text(encoding="utf8")
    source = source.replace("range(20)", f"range({seeds.start}, {seeds.stop})")
    namespace = {"__name__": "__main__", "__file__": str(HERE / "steps/s13_compare.py")}
    exec(compile(source, "s13_compare.py", "exec"), namespace)  # noqa: S102
    out = capsys.readouterr().out
    rows = {line[:17].strip(): line[17:].split() for line in out.splitlines()[1:]}
    assert all(float(rows[n][5]) < 0 for n in ("no backfill", "spread, not best", "no save on stop"))
    assert float(rows["no preemption"][1]) > float(rows["full"][1])
