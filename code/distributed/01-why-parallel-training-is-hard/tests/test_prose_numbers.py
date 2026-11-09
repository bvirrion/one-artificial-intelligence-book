"""Each claim the prose makes about a run: the phrase is in the text, and the output agrees. Timings are checked as ranges or
orderings only, since the measured steps are recaptured on a quiet machine."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/distributed/01-why-parallel-training-is-hard.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # without the generated links
OUT = HERE / "outputs"


def out(stem):
    return (OUT / f"{stem}.txt").read_text(encoding="utf8")


def rows(stem, header):
    lines = out(stem).splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header)) + 1
    table = {}
    for line in lines[start:]:
        parts = line.split()
        if not parts or not parts[0].isdigit():
            break
        table[int(parts[0])] = [float(x) for x in parts[1:] if x != "|"]
    return table


def number(stem, pattern):
    return float(re.search(pattern, out(stem)).group(1))


def test_model_size():
    assert "parameters 184,832" in out("s01_phases") and "184\\,832 parameters" in TEX
    assert "moves 739\\,kB from each worker" in TEX and 184_832 * 4 // 1000 == 739
    assert "median over 40 steps, after five steps of warm-up" in TEX


def test_naive_prediction_is_well_above_three():
    assert "speedup well above 3" in TEX
    assert number("s02_share", r"divides by 4: speedup ([\d.]+)") > 3.2


def test_about_twice_not_four_times():
    assert "about twice as fast, not four times" in TEX and "about half their ideal" in TEX
    speedup = rows("s04_speedup", "world   speedup")
    assert 1.6 <= speedup[4][0] <= 2.8 and 0.4 <= speedup[4][1] <= 0.7


def test_amdahl_too_optimistic_and_growing():
    assert "The prediction is too optimistic, and the serial fraction fitted at four workers is larger than at two" in TEX
    predicted, measured = (number("s05_amdahl", p) for p in (r"predicts at world 4: ([\d.]+)", r"measured ([\d.]+)"))
    assert predicted > measured
    assert number("s05_amdahl", r"fitted at world 4: ([\d.]+)") > number("s05_amdahl", r"fitted at world 2: ([\d.]+)")


def test_narrow_model_has_larger_serial_fraction():
    assert "The narrow model's serial fraction is larger than the wide model's" in TEX
    assert number("s06_second_point", r"fitted at world 4: ([\d.]+)") > number("s05_amdahl", r"fitted at world 4: ([\d.]+)")
    narrow, wide = rows("s06_second_point", "world       data"), rows("s05_amdahl", "world       data")
    assert 2.0 < wide[1][1] / narrow[1][1] < 4.5  # "its computing shrank by about three"
    assert "Its computing shrank by about three" in TEX


def test_contention():
    table = {}
    for line in out("s07_contention").splitlines()[2:]:
        p, w, fast, slow = line.split()
        table[(int(p), int(w))] = (float(fast), float(slow))
    quarter, whole = table[(1, 32)][0], table[(1, 128)][0]
    assert 0.18 < quarter / whole < 0.32  # "about a quarter of the time"
    assert table[(4, 32)][0] > quarter  # even the fastest of four is slower than a quarter alone
    assert "even the fastest of the four processes is slower than a quarter alone" in TEX


def test_weak_scaling_failure():
    table = rows("s08_weak", "world  examples/s")
    rate_speedup, steps4, time_speedup = table[4][1], table[4][2], table[4][4]
    assert rate_speedup > 2.0 and "well over twice as fast as one" in TEX
    assert time_speedup < 1.5 and "barely faster" in TEX
    assert table[1][2] / steps4 == 2 and "needs about half the steps, not a quarter" in TEX


def test_evaluation_on_rank_zero():
    table = rows("s09_rank0_eval", "world  training")
    assert table[4][1] > table[4][3]  # training-only speedup above the speedup with evaluation
    assert "they give different speedups" in TEX


def test_logging_all_reduce_absorbs_the_wait():
    table = rows("s10_scalar", "world       data")
    log_loss, all_reduce = table[4][2], table[4][3]
    assert log_loss > all_reduce and log_loss > 2.0
    step_with, step_without = table[4][5], rows("s04_speedup", "world       data")[4][4]
    assert step_with / step_without < 1.2  # "the step is no slower"
    assert "the step is no slower" in TEX


def test_imbalance_sets_the_step():
    table = rows("s11_imbalance", "rank")
    steps = [table[r][4] for r in range(4)]
    assert max(steps) / min(steps) < 1.05
    assert table[3][1] > 1.6 * max(table[r][1] for r in range(3))
    assert all(table[r][2] > 3 * table[3][2] for r in range(3))
    assert "Every rank's step takes the same time, which is the slow rank's time" in TEX


def test_simulation_rows():
    text = out("s12_project")
    assert "linear in P: P =    6, speedup  3.03" in text and "log2 P: P =   24, speedup  5.07" in text
    assert "$s = 1.7$, $p = 53$ and $c = 1.5$ milliseconds" in TEX
