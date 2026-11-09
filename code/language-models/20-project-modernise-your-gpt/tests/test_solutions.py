"""The solutions' numbers, recomputed: from the shapes and the A/A runs' spread where no run is needed, from the
cached runs (`reference`) where one is. The step timing of exercise 8 is not rerun here: it is the laptop's."""
import math
import re
import statistics
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
from answers import cache_bytes, parameter_deltas, rule_rates, seeds_needed  # noqa: E402
from harness import config  # noqa: E402

SOL = " ".join((ROOT / "parts/language-models/solutions/20-project-modernise-your-gpt.tex").read_text("utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
SD = 0.011609410166303038  # the A/A runs' standard deviation of a null gain, s02_noise


def test_floor_and_seeds():
    assert [round(2 * SD / math.sqrt(k), 4) for k in (1, 2, 3, 5, 10)] == [0.0232, 0.0164, 0.0134, 0.0104, 0.0073]
    assert seeds_needed(0.0017, SD) == 187 and round((2 * SD / 0.0017) ** 2, 1) == 186.5


def test_parameters_from_shapes():
    from lab.modern import ModernGPT

    d = parameter_deltas()
    assert d == {"rmsnorm": -320, "tie": -33_792, "rope": -4_096, "gqa": -8_192}
    size = {c: sum(p.numel() for p in ModernGPT(config((c,) if c else ())).parameters())
            for c in ("", "rmsnorm", "tie", "rope", "gqa", "swiglu")}
    assert all(size[c] - size[""] == d[c] for c in d) and size["swiglu"] - size[""] == -512
    assert 3 * 64 * 171 == 32_832 and 2 * 64 * 256 + 256 + 64 == 33_088 and 2 * (33_088 - 32_832) == 512


def test_cache():
    assert [cache_bytes(g, tokens=64) for g in (4, 2, 1)] == [65_536, 32_768, 16_384]
    assert 171_264 * 4 == 685_056 and 16 * 65_536 == 1_048_576
    assert round(65_536 / 685_056, 2) == 0.1 and round(32_768 / 685_056, 2) == 0.05


def test_rule_rates():
    upper, five, power = rule_rates(SD)
    assert round(upper, 4) == 0.0228 and round(1 / upper) == 44 and round(five, 3) == 0.109
    assert [round(power[g], 2) for g in (0.005, 0.01, 0.02)] == [0.10, 0.31, 0.84]
    assert math.comb(10, 3) == 120 and math.comb(9, 2) == 36 and round(120 * upper, 1) == 2.7


def test_counts():
    assert 2**5 == 32 and 32 * 3 == 96 and math.factorial(5) == 120 and 10 * 3 == 30


@pytest.mark.reference
def test_cached_answers():
    from answers import null_triples, pairing, runs_needed, tie_on_rmsnorm

    paired, unpaired, r = pairing()
    assert (round(paired, 4), round(unpaired, 4), round(r, 2)) == (0.0116, 0.0140, 0.39)
    assert round(1 - paired / unpaired, 2) == 0.17 and round(r**2, 2) == 0.15
    first, on_layer, on_rms = tie_on_rmsnorm()
    assert [round(v, 4) for v in first.values()] == [6.2735, 6.2843, 6.2743, 6.2838]
    assert [round(g, 4) for g in on_layer] == [-0.0594, -0.0901, -0.0769] and round(statistics.mean(on_rms), 4) == -0.0937
    assert [round(g, 4) for g in on_rms] == [-0.0994, -0.1005, -0.0811]
    assert runs_needed() == (10, 32, 120)
    means, mu = null_triples()
    assert round(max(means), 4) == 0.0079 and round(mu, 4) == -0.0045


def test_numbers_are_in_the_solutions():
    for number in ("0.0232", "187 seeds", "33\\,792", "8\\,192", "32\\,768", "685\\,056", "0.0140", "0.39",
                   "6.2838", "$-0.0937$", "0.109", "0.84 for 0.02", "2.7530", "2.9144", "158\\,464"):
        assert number in SOL, number
