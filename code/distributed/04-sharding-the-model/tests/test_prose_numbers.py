"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are checked as ranges or
orderings only, since the measured steps are recaptured on a quiet machine."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/04-sharding-the-model.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links
OUT = HERE / "outputs"


def out(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8")


def ints(line):
    return [int(x.replace(",", "")) for x in re.findall(r"\d[\d,]*", line)]


def zero_rows(stem):
    """{(world, stage): [weights, gradients, Adam state, total, sent]} from the table of s06, or {stage: ...} from s03-s05."""
    rows = {}
    for line in out(stem).splitlines()[3:]:
        n = ints(line)
        if stem == "s06_against_one":
            rows[n[0], n[1]] = n[2:7]
        else:
            rows[n[0]] = n[1:6]
    return rows


def test_ledger():
    text = out("s01_ledger")
    assert "268,672 parameters" in text and "268\\,672 parameters" in TEX
    counted = {line.split()[0]: ints(line) for line in text.splitlines()[3:]}
    assert counted["Adam"][0] - counted["Adam"][1] == 212 and "212 extra bytes" in TEX
    assert round(100 * (1 - counted["activations"][0] / counted["activations"][1])) == 16 and "16\\,\\% under it" in TEX
    assert round(counted["activations"][0] / 1e6, 1) == 10.8 and "10.8\\,MB against 4.3\\,MB" in TEX
    rows = {ints(line)[0]: ints(line)[1:] for line in out("s02_ddp_total").splitlines()[3:]}
    assert rows[1][0] == rows[2][0] == rows[4][0] == 4_298_964
    assert round(rows[4][3] / 1e6, 1) == 28.0 and round(rows[1][3] / 1e6, 1) == 15.1 and "28.0\\,MB" in TEX
    assert round(100 * rows[4][0] / rows[4][2]) == 61 and "it is 61\\,\\%" in TEX


def test_stages():
    rows = zero_rows("s05_weights_sharded")
    assert zero_rows("s03_opt_sharded")[1] == rows[1] and zero_rows("s04_grad_sharded")[2] == rows[2]
    assert rows[1][2] == 537_368 and "from 2\\,149\\,588 to 537\\,368 bytes" in TEX
    assert rows[1][4] == 1_612_032 == 3 * 1_074_688 // 2 and "sent 1\\,612\\,032 bytes a step" in TEX
    assert rows[2][1] == 380_992 and rows[2][4] == rows[1][4] and "fell to 380\\,992" in TEX
    assert rows[3][0] == 467_584 == 268_672 + 49_728 * 4 and "At most 467\\,584 bytes of weights" in TEX
    assert round(rows[3][3] / 1e6, 2) == 1.39 and "1.39\\,MB against 4.30\\,MB" in TEX
    assert rows[3][4] == 2_307_456 and round(rows[3][4] / rows[1][4], 2) == 1.43 and "1.43 times stages 1 and 2" in TEX
    assert len(set(re.findall(r"  (\w{12}) on every rank", out("s05_weights_sharded")))) == 1


def test_against_one():
    text = out("s06_against_one")
    gaps = [float(x) for x in re.findall(r"(\d\.\d\de-\d\d)  agree", text)]
    assert len(gaps) == 6 and min(gaps) >= 0.05 and max(gaps) < 0.08 and "by 0.05 to 0.08" in TEX
    assert "7.66e-02" in text and "0.077 at two ranks" in TEX


def test_fully_shard():
    by_block, root = out("s07_fully_shard"), out("s08_root_only")
    assert "of shape (64, 64), of which rank 0 holds (16, 64)" in by_block and "rows 0 to 15" in TEX
    assert "119,488 of 268,672" in by_block and 119_488 == 49_728 + 69_760 and "the root's 69\\,760" in TEX
    assert "268,672 of 268,672" in root
    assert by_block.splitlines()[-1] == root.splitlines()[-1]
    assert out("s09_full_tensor").count("RuntimeError after") == 4


def test_tensor_parallel():
    assert "gathered against whole: 7.2e-07" in out("s10_column") and "$7 \\times 10^{-7}$ at two ranks" in TEX
    values = [float(x) for x in re.findall(r"(\d\.\de-\d\d)", out("s11_row"))]
    assert max(values) < 1e-6
    text = out("s12_tp_seed")
    assert "rank of the hidden layer 256 then 256, loss 0.0003" in text
    assert "rank of the hidden layer 64 then 64, loss 0.0058" in text and "0.0058 against 0.0003" in TEX


def test_checkpoint():
    text = out("s13_activation")
    assert "10,793,476 bytes" in text and "1,847,812 bytes" in text and "from 10.8 to 1.8\\,MB" in TEX
    ratio = float(re.search(r"took (\S+) as long", text).group(1))
    assert 1.3 < ratio < 2.0 and f"factor of {ratio:.2f} in this run" in TEX
    assert "largest gradient difference 0.0e+00" in text
    rng = out("s14_activation_rng")
    assert "=True : largest gradient difference from the plain block 0.0e+00" in rng
    assert "1.5e-03, of a largest gradient 6.8e-03" in rng and "$1.5 \\times 10^{-3}$ on a largest gradient of $6.8 \\times 10^{-3}$" in TEX
