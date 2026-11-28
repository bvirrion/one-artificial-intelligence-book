"""The numbers chapter 26's prose quotes from its outputs, read from the captured files: if a
recapture changes one, the sentence that quotes it fails here."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join((ROOT / "parts/hardware/26-data-centres-and-power.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", TEX)


def out(stem):
    path = next((HERE / "outputs").glob(f"{stem}_*.txt"))
    return " ".join(path.read_text(encoding="utf8").split())


def test_layers_and_pue():
    s01 = out("s01")
    assert "11.47 MW" in s01 and "20.89 MW" in s01 and "9.42 MW, 82% on top" in s01
    assert "11.47~MW" in TEX and "20.89~MW" in TEX and "add 9.42~MW, 82\\,\\% on top" in TEX
    s02 = out("s02")
    assert "facility 21.93 MW" in s02 and "facility 22.77 MW" in s02 and "facility 32.17 MW" in s02
    assert "facility 33.21 MW" in s02 and "21.9 to 33.2~MW" in TEX and "22.77~MW; at the survey average of 1.54, 32.17" in TEX
    s03 = out("s03")
    assert "PUE on the GPUs only 12.50 MW -45.1%" in s03 and "12.50~MW, 45.1\\,\\% below the 22.77~MW" in TEX


def test_energy_and_tokens():
    s04 = out("s04")
    assert "GPT-3 1289.4 MWh, printed 1,287 (+0.2%)" in s04 and "(-0.8%)" in s04
    assert "21,588 MWh" in s04 and "39,321 MWh" in s04 and "42,860 MWh" in s04
    assert "1,289.4~MWh against the printed 1,287" in TEX and "make 21,588~MWh" in TEX
    assert "same hours make 39,321~MWh, and 42,860" in TEX
    s05 = out("s05")
    assert "at peak, 6 N 27.1 days, 10.6M GPU-hours, 1.72 J" in s05 and "26.3M GPU-hours, 4.25 J" in s05
    assert "35.1M GPU-hours, 5.67 J" in s05 and "30.84M GPU-hours, 4.98 J" in s05
    assert "10.6 million GPU-hours and 1.72~J" in TEX and "26.3 million hours and 4.25~J" in TEX
    assert f"{4.98 / 1.72:.1f}" == "2.9" and "2.9 times less" in TEX and "35.1 million of $8N$" in TEX


def test_swings_capping_cooling_sensitivity():
    s06 = out("s06")
    assert "10.32 MW, 49%" in s06 and "8.03 MW, 38%" in s06 and "100,000 GPUs: a swing of 49.0 to 63.0 MW" in s06
    assert "8.0 to 10.3~MW, 38 to 49\\,\\%" in TEX and "49 to 63~MW" in TEX
    s07 = out("s07")
    assert "average power 0.808" in s07 and "37,569 MWh in 83.8 days" in s07 and "in 78.4 days" in s07
    assert "the GPUs 21,588" in s07 and "the GPUs' 21,588~MWh" in TEX
    assert "1.24x the GPUs, 1.16x the work" in s07 and "1.67x the GPUs, 1.56x the work" in s07
    assert "1.12x the GPUs, 1.05x the work" in s07 and "1.28x the GPUs, 1.20x the work" in s07
    assert 39_321 - 37_569 == 1_752 and "about 1,750~MWh, 4.5\\,\\%, for five more days" in TEX
    assert "1.24 times the GPUs" in TEX and "1.16 times the work" in TEX and "1.56 times the work" in TEX
    assert "1.12 and 1.28 times the GPUs, 1.05 and 1.20 times the work" in TEX
    s08 = out("s08")
    assert "40.8 kW" in s08 and "2,247.93 litres" in s08 and "0.99 litres" in s08 and "3,420 times" in s08
    assert "2,248 litres a second" in TEX and "3,420 times" in TEX
    s09 = out("s09")
    assert "PUE 1.09: 36.1 GWh" in s09 and "a swing of 17.9" in s09 and "a swing of 16.3" in s09
    assert "gives 36.1~GWh" in TEX and "by 17.9~GWh" in TEX and "by 16.3" in TEX
