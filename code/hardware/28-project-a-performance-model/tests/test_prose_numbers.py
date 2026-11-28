"""The numbers chapter 28's prose quotes from its outputs, read from the captured files."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/28-project-a-performance-model.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_hardware_and_fit():
    s02 = out("s02")
    assert "ridge 153.02" in s02 and "2048 x 2304 x 2304: 737 FLOP/byte" in s02
    assert "ridge 295.37" in s02 and "1,489 FLOP/byte" in s02 and "formula 0.2644 s, netsim 0.2644 s" in s02
    assert "737 FLOPs a byte against the A100's ridge of 153" in TEX and "1,489 against 295" in TEX
    assert "0.2644~s" in TEX
    s03 = out("s03")
    assert "+9.7%" in s03 and "-18.5%" in s03 and "$-18.5$ to $+9.7\\,\\%$" in TEX
    s04 = out("s04")
    assert "f = 0.55, o = 0.0" in s04 and "1.7B +15.5%" in s04 and "15.5\\,\\% too fast" in TEX


def test_predictions_and_mutants():
    s05 = out("s05")
    for x in ("-9.9%", "+13.3%", "+18.9%", "-21.2%", "-35.2%", "median 13.3%, worst 35.2%",
              "ACCEPTED: same table worst 9.9%"):
        assert x in s05
    assert "worst error is 9.9\\,\\%" in TEX and "13 to 19\\,\\%" in TEX and "21 to 35\\,\\%" in TEX
    s06 = out("s06")
    assert "without, f = 0.49" in s06 and "median 11.6%, worst 37.4%" in s06
    assert "18B with -0.1% without +13.2%" in s06 and "1T with -9.9% without -16.5%" in s06
    assert "REJECTED: same table worst 16.5%" in s06
    assert "11.6\\,\\% against 13.3\\,\\%" in TEX and "13.2\\,\\% too fast" in TEX and "16.5\\,\\% too slow" in TEX
    s07 = out("s07")
    assert "test set 0.202, development set 0.084" in s07 and "test set 0.193, development set 0.107" in s07
    assert "1.7B +23.2%" in s07 and "REFUSED" in s07
    assert "from 0.202 to 0.193" in TEX and "0.084 to 0.107" in TEX and "23.2\\,\\% too fast" in TEX


def test_residuals_and_report():
    s08 = out("s08")
    assert "2304 +16%" in s08 and "20480 -11%" in s08 and "model ratio 1.018, published 1.294" in s08
    assert "model ratio 1.062, published 1.115" in s08 and "1.062 times" in TEX and "1.115 reported" in TEX
    assert "bubble 94%" in s08 and "23% +0%" not in s08
    assert "12% +1%" in s08 and "23% -3%" in s08 and "23% +9%" in s08 and "$+1$, $-3$ and $+9\\,\\%$" in TEX
    assert "1T 52.2%, Llama 43.5%" in s08 and "recomputation's FLOPs: 39.2%" in s08 and "39.2\\,\\%" in TEX
    assert "V = 4: -21.9%" in s08 and "$-22\\,\\%$" in TEX
    s09 = out("s09")
    assert "worst Llama 405B, 16,384, -35.2%" in s09 and "(V not published): -2.7%" in s09
