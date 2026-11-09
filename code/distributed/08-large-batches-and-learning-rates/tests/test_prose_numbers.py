"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are read as ranges."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/08-large-batches-and-learning-rates.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8")


def table(stem):
    """Rows of numbers keyed by their first number."""
    rows = {}
    for line in out(stem).splitlines()[1:]:
        cells = re.findall(r"nan|-?\d+\.\d+|\d+", line)
        if cells and line.strip()[0].isdigit():
            rows[int(cells[0])] = [float(c) for c in cells[1:]]
    return rows


def test_equivalence_and_budget():
    assert "largest weight difference 2.7e-07" in out("s01_equivalence") and "$2.7 \\times 10^{-7}$ after 50 steps" in TEX
    assert "400 steps, validation loss 4.583" in out("s02_budget")


def test_per_step_against_per_example():
    rows = table("s03_fixed_lr")
    assert rows[32][1:] == [4.583, 5.555] and rows[2048][1:] == [6.211, 5.541]
    assert "5.541 against 5.555 after 25 steps each" in TEX and "4.583 at 32 and 6.211 at 2\\,048" in TEX
    assert 25 * 2048 / (25 * 32) == 64 and "64 times as many examples" in TEX


def test_rules_and_seeds():
    rows = table("s04_linear")
    assert rows[128][1:] == [5.170, 4.990, 4.697] and rows[512][3] != rows[512][3]
    assert "4.697, against 5.170 at the fixed rate and 4.583 at batch 32" in TEX
    seeds = {int(b): [(float(m), float(e)) for m, e in re.findall(r"(\S+) \+- (\S+)", line)]
             for b, line in re.findall(r"^\s+(\d+)(.*)$", out("s05_seeds"), re.M)}
    gaps = []
    for batch in (128, 512):
        cells = [c for c in seeds[batch] if c[0] == c[0]]
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                (a, sa), (b, sb) = cells[i], cells[j]
                gaps.append((abs(a - b), abs(a - b) / (sa**2 + sb**2) ** 0.5))
    assert round(min(g for g, _ in gaps), 2) == 0.17 and round(max(g for g, _ in gaps), 2) == 0.47
    assert round(min(z for _, z in gaps)) == 7 and round(max(z for _, z in gaps)) == 23
    assert "0.17 to 0.47, are seven to twenty-three times" in TEX


def test_best_rate():
    text = out("s06_best_lr")
    best = {int(b): float(r) for b, r in re.findall(r"^\s+(\d+) .* (\S+)$", text, re.M)}
    assert best == {32: 2.0, 128: 2.83, 512: 2.83, 2048: 2.83}
    assert round(2.83 / 2.0, 1) == 1.4 and "it grew by 1.4" in TEX
    assert "4.00" in text and table("s06_best_lr")[2048][6] == 5.979


def test_steps_to_target():
    means = {int(b): float(m) for b, m in re.findall(r"batch\s+(\d+): steps \[[^]]*\], mean\s+([\d.]+)", out("s07_steps_to_target"))}
    assert round(means[32]) == 99 and round(means[64]) == 68 and round(means[32] / means[64], 2) == 1.45
    assert round(means[128]) == 60 and round(means[1024]) == 53
    assert "from 99 to 68, a factor 1.45" in TEX and "from 60 to 53" in TEX


def test_warmup_divergence_and_curvature():
    rows = table("s08_warmup")
    assert rows[128][1:] == [4.697, 4.725] and all(v != v for v in rows[512][1:] + rows[2048][1:])
    assert round(4.725 - 4.697, 2) == 0.03 and "costs 0.03" in TEX
    text = out("s09_diverge")
    assert "6.28  11.29" in text and "13609236480.00" in text and "6.28 to 11.29 in ten steps" in TEX
    assert "$1.4 \\times 10^{10}$" in TEX
    text = out("s10_curvature")
    assert "sharpness 0.172, stable below a rate of 22.1" in text
    rows = {float(r): [float(v) for v in vals.split()] for r, vals in re.findall(r"^(\d\.\d\d)\s+(.*)$", text, re.M)}
    assert rows[1.0][1] == 1.393 and rows[2.0][:2] == [1.700, 1.754] and rows[2.0][4:6] == [2.2, 2.2]
    assert rows[0.25][1] < 0.2 < rows[0.25][2] and rows[0.25][7] == 2.2 and rows[1.0][5] == 2.7
    assert "the limit falls to 2.2 to 2.7" in TEX and "to a limit of 2.2 at step 100" in TEX


def test_adam_and_sum():
    text = out("s11_adam")
    assert "batch  512:       6.036        5.312        5.058" in text and "batch  512:       5.405        5.133        4.430" in text
    assert "5.058 against 5.312" in TEX and "4.430 against 5.133" in TEX
    text = out("s12_sum")
    assert "4 ranks of 32, rate 0.25: gradients summed 4.697, averaged 5.170" in text and "summed nan" in text
    assert "4.697" in out("s04_linear")


def test_time_to_target():
    text = out("s13_time")
    alone = {int(b): float(t) for b, t in re.findall(r"one process, batch\s+(\d+):\s+(\S+) ms", text)}
    ranks = {int(w): float(t) for w, t in re.findall(r"(\d) ranks of 32, batch\s+\d+:\s+(\S+) ms", text)}
    assert sorted(alone) == [32, 64, 128, 256, 512, 1024] and sorted(ranks) == [2, 4]
    assert alone[32] < alone[128] < alone[1024] and 10 < alone[1024] / alone[32] < 100
    assert alone[32] < ranks[4] < alone[128]  # four ranks of 32: slower than one of 32, faster than one of 128
    assert "$99.3 \\times 5.3 \\approx 0.53$" in TEX and "$68.3 \\times 7.7 \\approx 0.53$" in TEX
