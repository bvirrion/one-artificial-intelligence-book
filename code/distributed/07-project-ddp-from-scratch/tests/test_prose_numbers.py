"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings and races are read as
ranges or structure only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/07-project-ddp-from-scratch.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def rows(text):
    return {int(s): (float(b), float(r), int(d)) for s, b, r, d in
            re.findall(r"step\s+(\d+): largest (\S+), root mean square (\S+),\s+(\d+) % differ", text)}


def test_frames_and_connect():
    assert "returned only part of it" in out("s01_frames") and "read 1,000,000" in out("s01_frames")
    assert out("s02_connect").count("rank 0 received: hello from rank") == 3
    assert "37\\,376 parameters" in TEX and "149\\,504 bytes" in TEX and 37_376 * 4 == 149_504


def test_nagle():
    times = [float(t) for t in re.findall(r"median round trip\s+(\S+) ms", out("s03_nodelay"))]
    assert len(times) == 4 and max(times[:3]) < 2 and 60 < times[3] < 120
    assert "88 ms per round trip" in TEX and "more than two hundred times the 0.4 ms" in TEX


def test_arrival_and_rank_order():
    first = out("s04_allreduce_first")
    assert re.search(r"bytes of the weights: \d distinct in 3 runs", first) and first.count("validation loss 4.616") == 3
    second = out("s05_rank_order")
    assert "bytes of the weights: 1 distinct in 3 runs" in second and second.count("from run 1 0.0e+00") == 3


def test_same_batch():
    text = out("s06_same_batch")
    assert "8 distinct windows in step 1, validation loss 5.017" in text
    assert "32 distinct windows in step 1, validation loss 4.640" in text
    assert "its validation loss is 5.017, against 4.640" in TEX


def test_checks_and_peers():
    text = out("s07_digest_agree")
    assert "rank 0: step 25: AssertionError" in text and text.count("weights f8ce359f636c") == 4
    sixth = (HERE.parent / "06-keeping-workers-consistent" / "outputs" / "s01_table_run.txt").read_text(encoding="utf8")
    assert "f8ce359f636c" in sixth and "ends at \\texttt{f8ce359f636c}" in TEX
    assert out("s08_none_grad").count("'NoneType' object has no attribute 'reshape'") == 4
    lost = out("s09_timeout")
    assert "PeerLost: connection closed after 0.0 s" in lost
    assert float(re.search(r"timed out after (\S+) s", lost).group(1)) < 3
    assert "in accept <- connect <- worker" in out("s10_accept") and "PeerLost: connection closed" in out("s10_accept")


def test_against_one_and_ddp():
    one = rows(out("s11_against_one"))
    assert one[1] == (2.8e-06, 1.5e-08, 2) and one[600] == (1.8e-06, 1.2e-07, 71)
    assert max(b for b, _, _ in one.values()) == one[1][0] and "$2.8 \\times 10^{-6}$" in TEX
    assert "from $1.5 \\times 10^{-8}$ to $1.2 \\times 10^{-7}$" in TEX and "from 2 to 71\\,\\%" in TEX
    parts = out("s12_against_ddp").split(":\n")
    ddp, both = rows(parts[2]), rows(parts[3])
    assert ddp[600][0] == 2.3e-06 and both[600][0] == 9.5e-07
    assert "$2.3 \\times 10^{-6}$ at step 600 against $1.8 \\times 10^{-6}$, and $9.5 \\times 10^{-7}$ from ours" in TEX


def test_speed_and_acceptance():
    ratios = [float(r) for r in re.findall(r"ratio (\S+)", out("s13_speed"))]
    assert len(ratios) == 2 and all(0.5 < r < 1.5 for r in ratios) and "0.72 to 1.01" in TEX
    assert out("s14_acceptance").count("PASS") == 5
