"""The solutions' numbers, recomputed: from formulas where no run is needed, and from the
cached runs (`reference`) where one is. Laptop minutes are quoted from the records and
checked only as phrases."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import answers  # noqa: E402

RAW = (ROOT / "parts/language-models/solutions/23-non-autoregressive-language-models.tex").read_text("utf8")
SOL = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def r3(x):
    return f"{x:.3f}"


def test_exercise_1_cost():
    c = answers.cost()
    assert c["positions"] == 1008 and c["ratio"] == 21.0 and c["measured"] == 24.0
    assert 16 + 31 == 47 and c["per_pass_ms"] == 20.25
    has("$16 + 17 + \\dots + 47 = 1\\,008$ positions", "a ratio of 21.0", "The measured 24",
        "47 positions", "20.25~ms a pass")


def test_exercises_2_3_6_formulas():
    s = answers.schedules()
    assert s["linear"]["left"] == [28, 25, 22, 19, 16, 12, 9, 6, 3, 0] == s["mask_predict"]
    assert s["linear"]["written"] == [4, 3, 3, 3, 3, 4, 3, 3, 3, 3]
    assert s["cosine"]["left"] == [31, 30, 28, 25, 22, 18, 14, 9, 5, 0]
    assert s["cosine"]["written"] == [1, 1, 2, 3, 3, 4, 4, 5, 4, 5]
    has("28, 25, 22, 19, 16, 12, 9, 6, 3, 0", "4, 3, 3, 3, 3, 4, 3, 3, 3, 3",
        "31, 30, 28, 25, 22, 18, 14, 9, 5, 0", "1, 1, 2, 3, 3, 4, 4, 5, 4, 5")
    same, distinct = answers.loop()
    assert same == 0 and round(distinct, 3) == 0.097 and round(24 / 31, 3) == 0.774
    has("$3/31 = 0.097$", "a loop of 24 tokens has 0.774")
    m = answers.modes()
    assert round(m["one_pass_sampled"], 2) == 0.48 and m["argmax_right"] == 0.6
    has("$0.6 \\times 0.4 + 0.4 \\times 0.6 = 0.48$", "\\emph{New} (0.6)", "\\emph{Angeles} (0.4)")


def test_problem_formulas():
    f = answers.fit()
    assert round(f["a"], 3) == 6.334 and round(f["b"], 4) == -0.5365 and round(f["passes"]) == 149
    line64 = f["a"] + f["b"] * 6
    assert round(line64, 3) == 3.115 and round(3.312 - line64, 2) == 0.20
    drops = [round(a - b, 3) for a, b in zip([8.733, 7.049, 5.545, 4.742, 4.152],
                                             [7.049, 5.545, 4.742, 4.152, 3.669], strict=True)]
    assert drops == [1.684, 1.504, 0.803, 0.590, 0.483]
    assert round(4.36 / 32, 3) == 0.136 and round(2.18 / 32, 3) == 0.068
    assert round(48 / 31.5, 2) == 1.52 and round(2.517 + 0.1, 3) == 2.617
    assert round(3.669 - 3.312, 3) == 0.357 and round(4.36 * 2, 1) == 8.7
    assert round(27.74 - 27.03, 2) == 0.71
    has("$a = 6.334$ and $b = -0.5365$", "\\approx 149$ passes", "$6.334 - 0.5365 \\times 6 = 3.115$",
        "0.20 above it", "1.684; 2 to 4, 1.504; 4 to 8, 0.803; 8 to 16, 0.590; 16 to 32, 0.483",
        "$4.36 / 32 = 0.136$~s", "$2.18 / 32 = 0.068$~s", "give 1.52", "at most 2.617",
        "the doubling from 32 to 64 gained 0.357", "about 8.7~s")


@pytest.mark.reference
def test_runs():
    n = answers.length()
    assert [r3(v) for v in n["n16"] + n["first16"] + n["n32"]] == [
        "4.474", "0.626", "4.626", "0.594", "4.742", "0.489"]
    has("score 4.474 with 0.626", "score 4.626 and 0.594", "the whole 32 score 4.742 and 0.489")
    t = answers.temperatures()
    assert [r3(v) for k in [(0.0, 8), (0.7, 8), (1.0, 8), (0.0, 32), (0.7, 32), (1.0, 32)]
            for v in t[k]] == ["4.649", "0.214", "4.418", "0.379", "4.742", "0.489",
                               "2.993", "0.153", "3.364", "0.242", "3.669", "0.293"]
    has("temperature 0 gives 4.649 and 0.214 distinct; 0.7, 4.418 and 0.379; 1, 4.742 and 0.489",
        "2.993 and 0.153; 3.364 and 0.242; 3.669 and 0.293", "by 0.31 nats at 32 passes")
    o = answers.order()
    assert [r3(v) for k in ("left_to_right", "random", "confidence") for v in o[k]] == [
        "4.182", "0.734", "6.048", "0.863", "3.669", "0.293"]
    assert round(o["left_to_right"][0] - 2.462, 2) == 1.72
    assert round(o["left_to_right"][0] - o["confidence"][0], 2) == 0.51
    has("scores 4.182 with 0.734", "6.048 and 0.863", "1.72 nats worse", "buys 0.51 nats")
    p = answers.passes64()
    assert [r3(v) for v in p] == ["3.312", "0.252"]
    has("64 passes score 3.312, with 0.252")


@pytest.mark.reference
def test_distillation():
    d = answers.distill()
    got = [r3(v) for k in ("real_8", "distilled_8", "real_32", "distilled_32") for v in d[k]]
    assert got == ["5.020", "0.572", "3.939", "0.291", "4.066", "0.449", "3.071", "0.231"]
    assert round(d["teacher_seconds"] / 60, 1) == 4.3 and round(d["seconds"] / 60, 1) == 5.8
    has("the control scores 5.020 with 8 passes and 4.066 with 32", "scores 3.939 and 3.071",
        "0.291 and 0.231 against 0.572 and 0.449", "written in 4.3 minutes", "5.8 laptop minutes",
        "the control scores 5.020 with 0.572", "the distilled decoder 3.939 and 0.291",
        "4.066 and 0.449 against 3.071 and 0.231")
    assert math.isclose(round(3.669 - 3.364, 2), 0.31)
