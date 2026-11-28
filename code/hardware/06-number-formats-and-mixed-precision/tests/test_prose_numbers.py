"""Each number chapter 6's prose quotes from a run: the phrase is in the text and the captured
output prints it, with the orderings the text relies on."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/06-number-formats-and-mixed-precision.tex")
               .read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    return (HERE / "outputs" / f"{stem}.txt").read_text(encoding="utf8").splitlines()[1:]


def curve(stem):
    return {int(r.split()[0]): [float(x) for x in r.split()[1:3]]
            for r in out(stem) if r.split() and r.split()[0].isdigit()}


def test_bits_and_formats():
    bits = " ".join(out("s01_bits"))
    assert "rebuilt 0.10000000149011612" in bits and "0.10000000149011612" in TEX
    rows = {r.split()[0]: r for r in out("s02_formats")}
    assert "max 65504 " in rows["float16"] and "least subnormal 5.96e-08" in rows["float16"]
    assert "eps 0.00781" in rows["bfloat16"] and "max 3.38953e+38" in rows["bfloat16"]


def test_rounding_and_sums():
    rnd = out("s03_round")
    assert "on 0 of 1,000,000" in rnd[0] and "on 499,550 of" in rnd[1]
    assert "499\\,550 of them" in TEX
    totals = [int(r.split()[-1]) for r in out("s04_sum")]
    assert totals == [256, 2048, 10000]
    assert "stops at 256 and the float16 one at 2\\,048" in TEX and "9\\,744 additions" in TEX


def test_gradients():
    rows = out("s05_gradients")
    assert "k =  256" in rows[3] and "77.5% to zero" in rows[3] and "77.5\\,\\%" in TEX
    assert "k =    1" in rows[1] and "90.2% subnormal" in rows[1] and "90.2\\,\\%" in TEX
    assert "96.1% to zero" in rows[4] and "96.1\\,\\%" in TEX
    assert "2.7% to zero" in rows[7] and "97.3% subnormal" in rows[7]
    assert "largest 3.81e-06" in rows[3] and "$3.8 \\times 10^{-6}$" in TEX


def test_unscaled_float16():
    c = curve("s06_fp16_training")
    assert c[25][1] == 5.505 and c[250][1] == 6.082 and c[250][0] == 3.963 and c[300][0] == 3.976
    assert all(5.4 <= b <= 6.1 for _, (_, b) in c.items()) and c[50][1] == 5.408
    assert min(b - a for a, b in c.values() if a < 4.5) > 1.0
    assert "skipped for inf or NaN: 0" in out("s06_fp16_training")[-1]
    assert "5.505 after 25 steps, 6.082 after 250, against 3.963" in TEX


def test_stagnation_and_master():
    rows = out("s07_stagnation")
    lost = [float(r.split()[1].rstrip("%")) for r in rows[1:]]
    assert lost == [2.2, 21.9, 83.5] and all(r.split()[2] == "0.0%" for r in rows[1:])
    assert "at $2 \\times 10^{-5}$, 83.5\\,\\%" in TEX
    c = curve("s08_master")
    assert c[300] == [3.976, 4.001] and "4.001 after 300 steps against 3.976" in TEX
    assert all(b >= a for a, b in c.values())  # bfloat16 slightly above float32 at every point


def test_static_scale():
    rows = out("s09_static_scale")
    assert "S = 2^0 " in rows[0] and "74.3%" in rows[0] and "36.4%" in rows[1]
    assert all("to zero   0.0%" in r for r in rows[2:7]) and "2.28e+03" in rows[6]
    c = curve("s09_static_scale")
    assert c[300] == [3.976, 3.970] and "3.970 against 3.976" in TEX
    assert "74.3\\,\\%" in TEX and "36.4\\,\\%" in TEX


def test_dynamic_trace():
    rows = out("s10_dynamic")
    trace = " ".join(rows[1:3])
    for pair in ("6: 2^26", "16: 2^27", "26: 2^28", "28: 2^27", "32: 2^23", "52: 2^25"):
        assert pair in trace
    assert "skip the same 11 steps" in TEX


def test_skip_and_clip():
    c = curve("s11_skip_forever")
    assert c[100] == [4.347, 5.653] and max(b for _, b in c.values()) - c[100][1] < 0.01
    assert "to 4.347 after 100 steps" in TEX and "sits at 5.653" in TEX
    right, wrong = out("s12_clip_order")
    assert "measures    0.5435" in right and "sees 0.5435" in right
    assert "3.562e+04" in wrong and "sees 1.526e-05" in wrong
    assert "$1.526 \\times 10^{-5}$" in TEX


def test_float8():
    rows = out("s13_fp8")
    assert "E4M3: max 448, least normal 2^-6, least subnormal 2^-9" in rows[0]
    assert "E5M2: max 57344" in rows[1]
    assert "relative error 1.0000, gradients to zero 100.0%" in rows[2]
    assert "error 0.0377" in rows[3] and "error 0.0801, gradients to zero 6.1%" in rows[4]
    assert "error 0.0746" in rows[5] and "error 0.0023" in rows[6]
    assert "error falls to 0.038, E5M2's to 0.075, against bfloat16's 0.0023" in TEX
