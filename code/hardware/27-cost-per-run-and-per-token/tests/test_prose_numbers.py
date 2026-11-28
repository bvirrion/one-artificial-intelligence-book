"""The numbers chapter 27's prose quotes from its outputs, read from the captured files."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/27-cost-per-run-and-per-token.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_run_rent_own():
    s01 = out("s01")
    assert "MFU 0.38: 28.0M" in s01 and "MFU 0.43: 24.7M" in s01 and "effective MFU 0.345" in s01
    assert "24.7 to 28.0 million GPU-hours" in TEX and "effective utilisation of 0.345" in TEX
    s02 = out("s02")
    assert "$113.6-128.5M" in s02 and "$250.4-283.3M" in s02 and "hours: $141.6M" in s02
    assert "\\$113.6 to \\$128.5 million" in TEX and "\\$250 to \\$283 million" in TEX
    assert f"{989.5 / 312:.2f}" == "3.17" and "3.17 times the hours" in TEX
    s03 = out("s03")
    for x in ("= $1.16 a useful hour", "= $1.42 a useful hour", "= $2.19 a useful hour", "$0.132/h"):
        assert x in s03
    assert "costs \\$1.16, of which energy is \\$0.13" in TEX and "half the time, \\$2.19" in TEX


def test_flops_and_double_count():
    s04 = out("s04")
    assert "$1.29 per 10^18 FLOPs" in s04 and "$3.73 per 10^18 useful FLOPs, 2.9x" in s04
    assert "costs \\$1.29" in TEX and "\\$3.73 each quintillion, 2.9 times" in TEX
    s05 = out("s05")
    assert "own $1.42/h" in s05 and "3.00 0.92" in s05 and "3.73 1.15" in s05 and "3.39 1.05" in s05
    assert "\\$3.00 to \\$3.73" in TEX and "\\$0.92 to \\$1.15" in TEX
    s07 = out("s07")
    assert "$ 141.6M" in s07 and "(+2.9%, 4.08M counted twice)" in s07
    assert "\\$4.08 million on a \\$141.6 million bill, 2.9" in TEX


def test_tokens_drivers_choice():
    s06 = out("s06")
    assert "context 2048, batch 1: H100 5.532" in s06 and "context 128, batch 512: H100 0.060" in s06
    assert "A100/H100 1.75" in s06 and "context 2048, batch 128: H100 -" in s06
    assert "\\$5.53 at batch 1" in TEX and "\\$0.060 at batch 512" in TEX and "92 times apart" in TEX
    assert round(5.532 / 0.060) == 92 and "rises to 1.75" in TEX
    s08 = out("s08")
    assert "base: $36.8M" in s08 and "swing $19.6M" in s08 and "swing $16.7M" in s08
    assert "swing $ 1.7M" in s08 and "costs \\$36.8 million" in TEX and "by \\$1.7 million" in TEX
    s09 = out("s09")
    assert "A100/H100 2.20 even at $1.45/h" in s09 and "A100/H100 1.14 even at $2.80/h" in s09
    assert "rent at \\$1.45 an hour" in TEX and "at \\$2.80, close to" in TEX and "2.2 times" in TEX
