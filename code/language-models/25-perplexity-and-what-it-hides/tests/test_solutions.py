"""The solutions' numbers, recomputed: from formulas and the coder where no model is needed,
and from the cached models (`reference`) where one is. Laptop seconds are quoted from the
runs and checked only as phrases."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import re  # noqa: E402

import answers  # noqa: E402

RAW = (ROOT / "parts/language-models/solutions/25-perplexity-and-what-it-hides.tex").read_text("utf8")
SOL = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def test_formulas_and_the_toy():
    t = answers.toy()
    assert f"{t['exact']:.3f}" == "22.444" and abs(t["exact"] - t["quantised"]) < 1e-6
    assert t["bits"] == 23
    has("$5\\log_2(11/5) + 4\\log_2(11/2) + 2\\log_2 11 = 5.688 + 9.838 + 6.919 = 22.444$",
        "The 23 bits exceed it by 0.56")
    p = answers.problem()
    assert f"{p['first_token_bits']:.2f}" == "9.04" and f"{100 * p['header_share']:.2f}" == "0.12"
    assert [f"{100 * x:.2f}" for x in p["empty_share"]] == ["0.33", "0.54"]
    assert p["table_bytes"] == 557568 and round(100 * p["adjusted"]["small"]) == 2496
    assert round(100 * p["adjusted"]["base"]) == 13608
    assert f"{p['breakeven_chars'] / 1e6:.1f}" == "10.6" and round(p["breakeven_chars"] / 13882) == 762
    assert [round(x) for x in p["biology_bytes"]] == [3951, 4309]
    assert f"{p['tie_share']:.3f}" == "0.080" and round(p["decode_minutes"]) == 49
    assert [f"{x:.3f}" for x in p["weighted"]] == ["2.947", "2.947"]
    c = p["contribution"]
    assert f"{c['biology']:+.4f}" == "+0.0378" and f"{c['quant']:+.4f}" == "-0.0226"
    assert abs(sum(c.values())) < 1e-4
    assert p["share"] == {"math": 0.082, "physics": 0.093, "biology": 0.138, "chemistry": 0.084,
                          "earth": 0.168, "quant": 0.434}
    has("$\\log_2 528 = 9.04$ bits", "$4/3\\,417 = 0.12$\\,\\%", "$20/6\\,042 = 0.33$\\,\\%",
        "$32/5\\,892 = 0.54$\\,\\%", "$528 \\times 528 \\times 2 = 557\\,568$ bytes",
        "= 2\\,496$\\,\\%", "= 13\\,608$\\,\\%", "= 10.6$ million characters, about 760 chapters",
        "= 3\\,951$ bytes", "$2.483 \\times 13\\,882/8 = 4\\,309$", "$f = 0.043/0.538 = 0.080$",
        "49 minutes", "generalist 2.947, specialist 2.947", "biology $+0.0378$",
        "quant $-0.0226$")


@pytest.mark.reference
def test_units_and_coders():
    u = answers.units()
    assert [f"{u[k]:.3f}" for k in ("bits_token", "bits_char", "chapter_chars_token",
                                     "xz_bits_token", "xz_nats_token")] == [
        "3.633", "1.828", "2.057", "6.983", "4.840"]
    assert f"{u['perplexity']:.2f}" == "12.40" and f"{u['xz_perplexity']:.1f}" == "126.5"
    has("Perplexity $e^{2.518} = 12.40$", "= 3.633$ bits per token", "= 2.057$ characters per token",
        "= 6.983$ bits per token, 4.840 nats per token, a perplexity of $2^{6.983} = 126.5$")
    q = answers.quantisation_cost()
    assert f"{q['exact']:,.1f}" == "27,359.1" and f"{q['counted']:,.1f}" == "27,296.5"
    has("27\\,359.1 bits", "27\\,296.5, 62.6 bits less")
    a = answers.adaptive()
    assert a == {"bytes": 6087, "right": True}
    has("The adaptive bigram writes 6\\,087 bytes")
    c = answers.characters()
    assert (c["alphabet"], c["bytes"], f"{c['bits_char']:.3f}", c["right"]) == (
        94, 6291, "3.623", True)
    has("Over 94 symbols", "writes 6\\,291 bytes, 3.623 bits per character")


@pytest.mark.reference
def test_runs():
    s = answers.scale_by_domain()
    gains = {d: f"{v[2]:.3f}" for d, v in s.items()}
    assert gains == {"math": "0.476", "physics": "0.400", "biology": "0.424",
                     "chemistry": "0.476", "earth": "0.412", "quant": "0.375"}
    has("math 0.476, chemistry 0.476, biology 0.424, earth 0.412, physics 0.400, quant 0.375",
        "2.820, as the small model had it, 3.244")
    w = answers.sliding()
    assert round(w["bytes"]) == 3380
    has("a bound of 3\\,380 bytes against 3\\,412", "in 0.78 laptop seconds")
    t = answers.temperature()
    assert [f"{t[k]:.4f}" for k in sorted(t)] == ["2.5757", "2.5309", "2.5210", "2.5175",
                                                   "2.5195", "2.5261", "2.5503"]
    assert min(t, key=t.get) == 1.0
    has("2.5757 at $\\tau = 0.8$, 2.5309 at 0.9, 2.5210 at 0.95, 2.5175 at 1, 2.5195 at 1.05,"
        " 2.5261 at 1.1, 2.5503 at 1.2")
