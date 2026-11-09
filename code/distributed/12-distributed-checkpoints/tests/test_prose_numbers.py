"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are read as ranges."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/12-distributed-checkpoints.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def steps_of(line):
    """{'weights': 300, ...} from a line 'step 300, shard 0: weights from step 300, exp_avg from step 302, ...'."""
    return {key: int(step) for key, step in re.findall(r"(\w+) from step (\d+)", line)}


def test_hook_and_target():
    assert "each owning 9,344 of the 37,376 weights" in out("s01_sharded")
    assert out("s01_sharded").count("757a19669b5c") == 2 and "step 400: loss 4.647" in out("s01_sharded")
    text = out("s02_mixed")
    assert "[300, 300, 200, 300]" in text and "step 400: loss 4.694" in text and "DIFFERENT" in text
    assert "The loss at step 400 is 4.694 where the unbroken run had 4.647" in TEX and "The 37\\,376 weights" in TEX
    assert "three files hold step 300 and one holds step 200" in TEX


def test_marker():
    text = out("s03_marker")
    assert "'shard-2.pt': 59820" in text and "'shard-0.pt': 119641" in text and "COMMIT" not in text.split("holds:")[1]
    assert "latest complete checkpoint: 200" in text and text.count("757a19669b5c") == 2
    assert "59\\,820 bytes of 119\\,641" in TEX and "The newest complete step is 200" in TEX


def test_marker_early_and_checksum():
    text = out("s04_marker_early")
    assert "'COMMIT': 0" in text and "latest complete checkpoint: 300" in text and "[Errno 22] Invalid argument" in text
    assert "\\texttt{Invalid argument}" in TEX
    assert "shard-2.pt: the bytes are not those the manifest recorded" in out("s05_checksum")


def test_reshard():
    assert "tensor a (18688)" in out("s06_reshard_naive") and "tensor b (9344)" in out("s06_reshard_naive")
    assert "expects 18\\,688 values" in TEX and "holds 9\\,344" in TEX
    lines = out("s07_reshard").splitlines()[1:]
    assert len(lines) == 5 and all(line.endswith("loss of step 301 4.788748") for line in lines)
    for line in lines:
        before, after = re.search(r"weights (\w+) -> (\w+)", line).groups()
        assert before == after
    assert "4.788748 every time" in TEX
    assert -(-37_376 // 3) == 12_459 and 3 * 12_459 - 37_376 == 1 and "12\\,459 to 24\\,918" in TEX


def test_library():
    text = out("s08_library")
    assert "'.metadata'" in text and all(f"'__{r}_0.distcp'" in text for r in range(4))
    assert all(line.endswith("4.788748") for line in text.splitlines()[2:]) and "4.788748 again" in TEX


def test_async():
    rows = [steps_of(line) for line in out("s09_async").splitlines()[1:4]]
    for saved, row in zip((100, 200, 300), rows, strict=True):
        assert row["weights"] == saved and len(set(row.values())) == 4  # four tensors, four different steps
    assert rows[2] == {"weights": 300, "exp_avg": 303, "exp_avg_sq": 305, "adam_step": 308}
    assert ("weights from step 300, first moments from 303, second moments from 305, Adam's count from 308" in TEX)
    assert "are new" in out("s09_async")


def test_snapshot():
    text = out("s10_snapshot")
    rows = [steps_of(line) for line in text.splitlines()[1:4]]
    assert all(set(r.values()) == {s} for s, r in zip((100, 200, 300), rows, strict=True))
    assert "the unbroken run's" in text
    table = {int(m[0]): (float(m[2]), float(m[3])) for m in re.findall(r"^\s+(\d+)\s+([\d,]+)\s+(\S+)\s+(\S+)$", text, re.M)}
    assert round(table[1][0]) == 252 and round(table[4][0]) == 71 and all(snap < 1 for _, snap in table.values())
    assert all(table[a][0] > table[b][0] for a, b in ((1, 2), (2, 4), (4, 8), (8, 16)))
    assert "252\\,ms on one rank and 71\\,ms on four" in TEX and "well under a millisecond" in TEX


def test_store_and_retention():
    text = out("s11_store")
    assert "keys of step 300: ['shard-0', 'shard-1', 'shard-3']" in text and "latest complete: 200" in text
    assert [int(g) for g in re.findall(r"gets: (\d+)", text)] == [12, 12, 8, 6]
    assert "12 on four ranks" in TEX and "12 on three, 8 on two, 6 on one" in TEX
    text = out("s12_retention")
    assert "room first, rank 2 died at step 300: steps on the store [300], latest complete None" in text
    assert "commit first, rank 2 died at step 300: steps on the store [200, 300], latest complete 200" in text


def test_tear_numbers_in_prose():
    import math
    p = 1 - math.exp(-16_000 * 60 / (5 * 365 * 24 * 3600))
    assert round(100 * p, 1) == 0.6 and 4 <= p * 24 * 30 <= 5
    assert "At 16\\,000 machines that is 0.6\\,\\%, four or five torn saves a month" in TEX
