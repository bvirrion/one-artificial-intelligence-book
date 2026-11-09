"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. The check timings are read as a range only."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/06-keeping-workers-consistent.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def vals(stem):
    return [float(v) for v in re.findall(r"validation loss (\d\.\d+)", out(stem))]


def digests(stem):
    return re.findall(r"weights ([0-9a-f]{12})", out(stem))


def test_seeds_and_schedule():
    assert len(set(digests("s01_table_run"))) == 1 and set(vals("s01_table_run")) == {5.0938} and "against 5.09" in TEX
    seeds = vals("s02_seeds")
    assert len(set(digests("s02_seeds"))) == 4 and all(abs(v - 5.29) < 0.015 for v in seeds) and "near 5.29" in TEX
    sched = vals("s03_sched")
    assert sched == [5.1019, 4.6579, 4.6579, 4.6579] and "Ranks 1 to 3 end at 4.66, rank 0 at 5.10" in TEX


def test_check():
    text = out("s04_check")
    assert text.count("step 25, stopped by") == 4 and "stopped by AssertionError" in text and "stops at step 25" in TEX
    shares = [float(v) for v in re.findall(r"took (\d\.\d) %", text.split("every rank")[1])]
    assert len(shares) == 4 and all(0.3 <= s <= 2.0 for s in shares) and "about 1\\,\\% of the time" in TEX


def test_dropout():
    assert "ratio 1.06" in out("s05_dropout") and "Six per cent" in TEX


def test_samplers():
    text = out("s06_sampler")
    assert "rank 2: [2, 6, 0]" in text and "rank 3: [3, 7, 1]" in text
    assert "rank 2: [7, 0, 4]" in text and "rank 3: [5, 8, 1]" in text and "the two repeated are 4 and 1" in TEX
    epochs = re.findall(r"set_epoch (\w+)\s*: (\d+) different batches.*?loss (\d\.\d+)", out("s07_set_epoch"))
    assert [(e, int(n)) for e, n, _ in epochs] == [("False", 20), ("True", 160)] * 2
    v = [float(x) for _, _, x in epochs]
    assert (round(v[0] - v[1], 3), round(v[2] - v[3], 3)) == (0.001, 0.003) and "0.001 and 0.003 worse" in TEX
    assert (round(v[0] - v[2], 3), round(v[1] - v[3], 3)) == (0.013, 0.014) and "differ by 0.013 and 0.014" in TEX


def test_padding():
    text = out("s08_padding")
    assert "mean 4.9952" in text and "3 ranks: mean loss 4.9023 over 12" in text and "4 ranks: mean loss 4.9023 over 12" in text
    assert "scores 4.9952 at one or two ranks and 4.9023 at three or four" in TEX and "4.53 and 4.34" in TEX
    assert round(4.9952 - 4.9023, 3) == 0.093 and "is 0.093 lower" in TEX
    drop = out("s09_drop_last")
    assert "3 ranks: pad 4.9023 over 12; drop 4.3952 over 9; mask 4.9952 over 10" in drop and "reports 4.3952" in TEX
    assert drop.count("mask 4.9952 over 10") == 4


def test_buffers():
    own = vals("s10_buffers")
    assert len(set(digests("s10_buffers"))) == 1 and len(set(own)) == 4
    assert (round(min(own), 4), round(max(own), 4)) == (0.0438, 0.0469) and "from 0.0438 to 0.0469" in TEX
    text = out("s11_syncbn")
    assert "expected input tensor to be on GPU or XPU or privateuseone" in text and "GPU or XPU or privateuseone" in TEX
    assert set(vals("s11_syncbn")) == {0.043819} and "at 0.0438" in TEX


def test_order_and_tolerance():
    text = out("s12_param_order")
    same, per_rank = text.split("a different value per rank")
    assert same.count("dd8bf68af16b") == 4 and "0.0386" in same and "consistent 0.0386" in TEX
    losses = [float(v) for v in re.findall(r"loss (\d\.\d+)", per_rank)]
    assert len(set(digests("s12_param_order")[4:])) == 3 and all(v > 0.0386 for v in losses)
    tol = out("s13_tolerance")
    assert "4 ranks against 4 ranks, a second run       0.0e+00" in tol
    assert "2.4e-06" in tol and "7.9e-02" in tol and "$2.4 \\times 10^{-6}$ on weights up to 4.2" in TEX
    assert round(float(re.search(r"largest weight\s+(\S+)", tol).group(1)), 1) == 4.2
