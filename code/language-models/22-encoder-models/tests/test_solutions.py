"""The solutions' numbers, recomputed: from formulas where no run is needed, and from the cached runs (`reference`)
where one is. Laptop minutes are quoted from the records and checked only as phrases."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import answers  # noqa: E402

SOL = " ".join((ROOT / "parts/language-models/solutions/22-encoder-models.tex").read_text("utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # term links off
TEX = " ".join((ROOT / "parts/language-models/22-encoder-models.tex").read_text("utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def test_exercise_1_shares():
    s = answers.shares()
    assert round(s["unchanged"], 4) == 0.1002 and round(s["se_chosen"], 4) == 0.0020
    assert round(s["se_masked"], 4) == 0.0057 and round(s["se_unchanged"], 4) == 0.0043
    z = [round(abs(4977 / 32768 - 0.15) / s["se_chosen"], 1), round(abs(0.794 - 0.8) / s["se_masked"], 1),
         round(abs(0.103 - s["unchanged"]) / s["se_unchanged"], 1)]
    assert z == [1.0, 1.1, 0.7]
    has("$0.1 + 0.1/512 = 0.1002$", "lie 1.0, 1.1 and 0.7 standard errors")


def test_exercises_3_and_5_formulas():
    p = answers.predictions()
    assert p["encoder_main"] == 307_200 and p["base"] == 11_264_000 and round(p["ratio"], 1) == 36.7
    assert p["rate15_500"] == 76_800 and p["rate30_500"] == 153_600
    q = answers.pseudo()
    assert q["product"] == [[0.64, 0.04], [0.04, 0.64]] and round(q["sum"], 2) == 1.36
    assert q["renormalised"][0] == [0.4706, 0.0294]
    has("36.7 times", "76\\,800 at 15\\,\\% and 153\\,600 at 30\\,\\%", "the sum is 1.36", "0.4706 and 0.0294")


def test_problem_arithmetic():
    assert round((0.267 - 0.218) / 4, 4) == 0.0123 and round(0.133 / 0.01225) == 11
    assert round(9 / 4 / 1.6, 1) == 1.4 and round(14643 * 100 * 4 / 1e6, 2) == 5.86
    assert round(14643 * 128 * 4 / 1e6, 2) == 7.5 and round(1 / 14643, 7) == 0.0000683
    times = [round(x * 14643) for x in (0.036, 0.028, 0.018, 0.011)] + [round(x * 1464.3) for x in
                                                                           (0.136, 0.058, 0.039, 0.020)]
    assert times == [527, 410, 264, 161, 199, 85, 57, 29]
    assert [round(114 / 20 * k) for k in (5, 10, 50, 100)] == [28, 57, 285, 570]
    has("about 527 and 199 times", "the base model 410 and 85", "the encoder's mean 264 and 57",
        "its first token 161 and 29", "= 5.86$~MB", "= 7.50$~MB", "about 1.4 laptop minutes")


@pytest.mark.reference
def test_exercises_2_4_6_from_the_cached_runs():
    k = answers.by_kind()
    assert [round(k[n][0], 3) for n in ("masked", "random", "unchanged", "all")] == [0.216, 0.140, 0.865, 0.274]
    assert [k[n][1] for n in ("masked", "random", "unchanged", "all")] == [1978, 235, 245, 2458]
    left = answers.left_only()
    assert round(left["base_left"], 3) == 0.348 and round(left["base_left_masked"], 3) == 0.345
    t = answers.the_share()
    assert round(t["share"], 4) == 0.0244 and round(t["predicted_gain"], 4) == 0.0020
    assert round(answers.unigram_entropy(), 2) == 5.29
    has("1\\,978 hold the mask, 235 a random token and 245 the original", "0.216 of the masks",
        "0.140 of the random tokens and 0.865 of the unchanged ones", "$0.865 \\times 245 / 2\\,458 = 0.086$",
        "is right 0.348 of the time, and 0.345", "2.44\\,\\% of the chosen targets", "$0.0244 \\times 0.083 = 0.0020$")
    assert "the 5.29 nats" in TEX


@pytest.mark.reference
def test_problem_account():
    a = answers.account()
    assert [round(a["top"][k], 3) for k in (1, 5, 8, 10, 20)] == [0.036, 0.102, 0.129, 0.136, 0.192]
    assert round(a["per_candidate_10_20"], 4) == 0.0056 and a["in_50ms"] == 8
    assert round(a["chance_first"], 4) == 0.0096 and round(a["train_minutes"]) == 4
    has("0.036 for $k = 1$, 0.102 for 5, 0.136 for 10 and 0.192 for 20", "8 candidates fit in 50~ms",
        "put the answer first for 0.129", "$0.129 / 8 = 0.016$", "$0.192 / 20 = 0.0096$")


@pytest.mark.reference
def test_exercises_7_and_8_runs():
    c = answers.contrastive()
    assert round(c["recall1"], 3) == 0.019 and round(c["recall10"], 3) == 0.060
    assert round(c["curve"][-1][1], 2) == 1.94 and round(c["chance"], 2) == 3.47 and round(c["seconds"] / 60, 1) == 7.3
    r = answers.rerank_long()
    assert round(r["mean_first"], 3) == 2.075 and round(r["mean_last"], 3) == 2.062
    assert round(r["recall1"], 3) == 0.009 and r["pairs"] == 48_000 and round(r["minutes"]) == 14
    assert round(12.8e6 / 48_000) == 267 and round(math.log(8), 3) == 2.079
    has("from the raw vectors' 0.039 to 0.060", "from 0.018 to 0.019, in 7.3 laptop minutes", "is 1.94",
        "averages 2.075 over the first ten records and 2.062", "first 0.9\\,\\% of the time",
        "$3\\,000 \\times 16 = 48\\,000$ pairs", "267 times as many")
