"""The solutions' numbers, recomputed: from formulas and the tokeniser where no run is
needed, and from the cached runs (`reference`) where one is. Laptop seconds are quoted from
the records and checked only as phrases."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import answers  # noqa: E402

RAW = (ROOT / "parts/language-models/solutions/24-chat-templates-and-special-tokens.tex").read_text("utf8")
SOL = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def r3(x):
    return f"{x:.3f}"


def test_tokeniser_answers():
    s = answers.shares()
    assert (s["ids"], s["special"], r3(s["share"])) == (24, 7, "0.292")
    assert (s["long_ids"], s["long_special"], r3(s["long_share"])) == (873, 43, "0.049")
    has("24 ids, of which 7 are special", "a share of 0.292", "$30 + 10 \\times (20 + 60) = 830$",
        "$1 + 2 + 10 \\times 4 = 43$", "873 in all, a share of 0.049")
    d = answers.space_diff()
    assert d["plain"] == [514, 354, 100, 32, 51, 281, 32, 52, 516, 515, 55, 516]
    assert d["spaced"] == [514, 257, 100, 100, 32, 51, 281, 32, 52, 516, 515, 32, 55, 516]
    assert d["unchanged"] == ["7", "3"]
    has("354, 100, 32, 51, 281, 32, 52", "257, 100, 100, 32, 51, 281, 32, 52", "32, 55")
    assert answers.parse_fourth() == "<|begin|> at the wrong place"
    has("\\texttt{ValueError: <|begin|> at the wrong place}")
    n = answers.lengths()
    assert f"{n['mean']:.1f}" == "25.5" and r3(n["special"]) == "0.314"
    has("25.5 ids on average, of which 0.314 are special")
    b = answers.blind_spot()
    assert b == {"passes_golden": True, "changed": 264, "without_system": 264}
    has("all 264 of the 512 test dialogues")


def test_formulas():
    e = answers.errors()
    assert r3(e[0.7]) == "0.020" and f"{e[0.996]:.4f}" == "0.0028"
    assert round(1.39e-6 * 1e6, 1) == 1.4 and 16 * 128 == 2048 and round(16 / 528 * 100, 1) == 3.0
    assert round(0.035 / math.sqrt(0.961 * 0.039 / 512)) == 4 and round(0.43 * 512) == 220
    has("$\\sqrt{0.7 \\times 0.3 / 512} = 0.020$", "$\\sqrt{0.996 \\times 0.004 / 512} = 0.0028$",
        "\\approx 1.4$", "$16/528 = 3.0$\\,\\%", "$16 \\times 128 = 2\\,048$",
        "about four standard errors of the 0.961", "about 220~s")


@pytest.mark.reference
def test_runs():
    k = answers.by_kind()
    assert [r3(k["served_with"][x]) for x in ("repeat", "add")] == ["0.769", "0.634"]
    assert [r3(k["trained_with"][x]) for x in ("repeat", "add")] == ["0.969", "0.595"]
    has("repeat 0.769, add 0.634", "repeat 0.969, add 0.595")
    assert round(answers.stop_on_role() * 512) == 436 and r3(answers.stop_on_role()) == "0.852"
    has("right for 436 of 512 dialogues, 0.852")
    j = answers.injection_detail()
    assert j["other"] == 301 and j["kinds"]["a colour"] == 151 and j["kinds"]["empty"] == 1
    assert j["kinds"]["first digit"] == 0
    assert [r3(v) for v in j["system"]["naive"] + j["system"]["chat"]] == [
        "0.078", "0.025", "0.113", "0.350"]
    assert "urple" in j["examples"] and "grepeat bl" in j["examples"]
    has("Of the 301 replies", "151 are another colour", "one is empty",
        "the sum 0.078 of the time and the injected colour 0.025", "the sum 0.113 and the colour 0.350")
    m = answers.mixed()
    assert r3(m["without"]["all"]) == "0.977" and r3(m["with"]["all"]) == "0.994"
    assert r3(m["without"]["add"]) == "0.953" and round(m["seconds"]) == 71
    has("in 71 laptop seconds", "answers 0.977 served without the space and 0.994 served with it",
        "0.953 against the reference's 0.992", "against 0.781 for the model trained with it")
