"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. The one timing is checked as an
ordering only, since the measured step is recaptured on a quiet machine."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/05-sharding-in-jax.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def total(stem, name):
    return int(re.search(rf"{name}.*?: ([\d,]+) bytes", out(stem)).group(1).replace(",", ""))


def test_placements():
    assert "4 devices on 1 core" in out("s01_devices")
    assert out("s02_mesh").count("shape (2, 12)") == 4 and "each device holds 2 of the 8 rows" in TEX
    assert out("s03_other_axis").count("shape (8, 3)") == 4 and "$8 \\times 3$ each" in TEX
    two = out("s04_two_axes")
    assert two.count("shape (4, 6)") == 4 and "a $4 \\times 6$ block" in TEX
    assert "device 0: shape (4, 12), rows 0:4" in two and "device 1: shape (4, 12), rows 0:4" in two


def test_jit_and_text():
    lines = out("s05_jit_output").splitlines()
    assert lines[1].endswith("-> PartitionSpec('x', None), shards (2, 16)")
    assert "-> PartitionSpec(), shards (8, 16)" in lines[2] and "-> PartitionSpec(), shards (8, 16)" in lines[3]
    text = out("s06_read_text")
    assert "all-reduce f32[8,16] over [1,4]<=[4]" in text and "all-gather f32[8,12] over [1,4]<=[4]" in text
    assert text.count("  all-") == 2 and "$8 \\times 12$ values, which is fewer" in TEX


def test_maps():
    assert "loss 0.020507 after 300 steps, 0 collectives" in out("s07_model") and "0.020507 after 300 steps" in TEX
    assert total("s08_data_map", "data map") == 4_612 == (64 * 16 + 64 + 64 + 1) * 4
    assert "$(64 \\cdot 16 + 64 + 64 + 1) \\times 4 = 4\\,612$ bytes" in TEX
    gaps = [float(g) for g in re.findall(r"(\d\.\de-\d\d) from one device", out("s09_model_map"))]
    assert len(gaps) == 2 and max(gaps) < 5e-9 and "$2 \\times 10^{-9}$" in TEX
    assert total("s09_model_map", "model map") == 1_024 == 256 * 4 and "1\\,024 bytes" in TEX
    rows = [[int(n.replace(",", "")) for n in line.split()] for line in out("s10_compare").splitlines()[3:]]
    assert all(r[1] == 4_612 and r[2] == 4 * r[0] for r in rows) and round(4_612 / 4) == 1_153 and "\\approx 1\\,153$ examples" in TEX
    assert total("s11_two_d", "both maps") == 2_820 == (16 * 32 + 32 + 32 + 1) * 4 + 128 * 4 and "2\\,820 bytes in all" in TEX
    assert "[2,2]<=[4]" in out("s11_two_d") and "[2,2]<=[2,2]T(1,0)" in out("s11_two_d") and "{{0,2},{1,3}}" in out("s11_two_d")


def test_failures():
    assert "should be divisible by 4, but it is equal to 254" in " ".join(out("s12_not_divisible").split())
    text = out("s13_hidden_move")
    first, then = total("s13_hidden_move", "by feature"), int(re.search(r"moves ([\d,]+) bytes", text).group(1).replace(",", ""))
    assert (first, then) == (70_148, 131_588) and round(then / 4_612, 1) == 28.5
    assert "70\\,148 bytes" in TEX and "131\\,588 bytes, 28.5 times" in TEX
    assert "W1 is held as PartitionSpec('x',)" in text and "other 299 steps" in text and "the other 299 steps" in TEX
    assert "transfer_guard('disallow'): no error" in text and "does not match the sharding" in text
    speed = float(re.search(r"speedup (\S+)", out("s14_no_speedup")).group(1))
    assert speed < 1 and "Four virtual devices took longer than one" in TEX
