"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are read as ranges."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/13-elastic-and-fault-tolerant-training.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def test_target_and_restarts():
    assert "weights f21c2b945fe8" in out("s01_torchrun") and "'TORCHELASTIC_MAX_RESTARTS': '0'" in out("s01_torchrun")
    assert "The fingerprint \\texttt{f21c2b945fe8} is the target" in TEX
    text = out("s02_kill_one")
    assert "exitcode : 7" in text and "exitcode : -15" in text and "(SIGTERM)" in text
    zero, resumed = out("s03_from_zero"), out("s04_resume")
    assert "steps computed: 990 for 300" in zero and zero.count("starts at step 0") == 4 and "f21c2b945fe8" in zero
    assert "steps computed: 390 for 300" in resumed and resumed.count("starts at step 200") == 3
    assert "f21c2b945fe8" in resumed
    assert "computed 990 steps to make 300 steps of progress" in TEX and "This run lost 690 steps" in TEX
    assert "cost 90 steps instead of 690" in TEX


def test_heartbeats():
    beat, liar, progress = out("s05_heartbeat"), out("s06_liar"), out("s07_progress")
    assert "last steps [150, 150]" in beat and 1.9 <= float(re.search(r"noticed (\S+) s", beat)[1]) <= 2.6
    assert "nothing noticed in 10 s" in liar
    assert "last steps [150, 150]" in progress and 1.9 <= float(re.search(r"noticed (\S+) s", progress)[1]) <= 2.6
    assert "Both files stop at step 150" in TEX and "sees nothing for ten seconds" in TEX


def test_delay_table():
    rows = {int(a): (int(b.replace(",", "")), float(c)) for a, b, c in
            re.findall(r"^\s+(\d+)s\s+([\d,]+)\s+\S+s\s+(\S+)$", out("s08_delay"), re.M)}
    assert rows[30] == (2793, 703.4) and rows[60][0] == 77 and rows[600][1] == 8.8
    assert min(rows, key=lambda k: rows[k][1]) == 600
    assert "from 2\\,793 a month at 30 seconds to 77 at 60" in TEX and "8.8 hours a month at 600 seconds" in TEX
    assert "against 703 hours for a limit of 30 seconds" in TEX


def test_crash_loop_and_budget():
    text = out("s09_poison")
    starts = [int(s) for s in re.findall(r"starts at step (\d+)", text)]
    assert starts[:3] == [0, 200, 200] and "fails at step 212" in text and "still running" in text
    budget = out("s10_budget")
    assert budget.count("failed at step 212") == 4 and "budget spent after 4 attempts" in budget
    assert "page after 15.4 minutes" in budget and "  600s" in budget
    assert "costs four attempts and a page" in TEX and "eight retries wait 15.4 minutes" in TEX


def test_rendezvous_and_shrink():
    text = out("s11_rendezvous")
    assert "generation 1: worker 3 is rank 3 of 4" in text and "generation 2: worker 3 is rank 2 of 3" in text
    assert "worker 3 became rank 2" in TEX
    text = out("s12_shrink")
    assert "3 workers, 8 sequences each, start at step 100" in text
    losses, weights = re.findall(r"loss (\S+),", text), re.findall(r"weights (\w+)", text)
    assert losses == ["4.6536", "4.6536"] and weights[0] != weights[1]
    assert "the unbroken run's to four decimals, and the fingerprint differs" in TEX
