"""The numbers chapter 26's solutions quote, rerun: every exercise script and the weekend
problem, and the by-hand exercises as arithmetic. All published inputs; nothing is measured."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/26-data-centres-and-power.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_by_hand():
    assert f"{0.09 / 1.09:.1%}" == "8.3%" and f"{0.54 / 1.54:.1%}" == "35.1%" and "8.3\\,\\% at 1.09" in SOL
    assert round(14.8 * 24 * 10_000 * 330 * 1.10 / 1e6, 1) == 1289.4 and "= 1{,}289.4$~MWh" in SOL
    assert round(1e6 / 630) == 1587 and round(1e6 / 490) == 2041 and "1,587 to 2,041 GPUs" in SOL
    assert round(700 / 1.09) == 642 and "642~W" in SOL


def test_tdp_years_season():
    ex3 = run("ex3_tdp")
    assert "Evolved Transformer NAS 10.1 MWh, 1.35x" in ex3 and "Switch Transformer 328.5 MWh, 1.84x" in ex3
    assert "Meena 361.6 MWh" in ex3 and "GPT-3 1172.2 MWh, 0.91x" in ex3
    assert "1.35 to 1.84 times" in SOL and "1,172.2~MWh, 0.91 times" in SOL
    ex4 = run("ex4_google_years")
    assert "overhead 36,599 MWh" in ex4 and "overhead 16,469 MWh" in ex4
    assert "20,129 MWh a year saved, 9.2% of the 2008 total" in ex4 and "20,129~MWh a year saved, 9.2" in SOL
    ex5 = run("ex5_season")
    assert "January 41,287 MWh, July 58,588 MWh: 17,301 MWh more, 42%" in ex5
    assert "41,287~MWh and July's 1.49 gives 58,588: 17,301~MWh, 42" in SOL


def test_power_limited_and_cooling():
    ex7 = run("ex7_power_limited")
    for line in ("21,584 GPUs, 307.0", "3,016 servers, 24,128 GPUs, 321.3", "3,457 servers, 27,656 GPUs, 368.3"):
        assert line in ex7
    assert "21,584 GPUs, which at 400 TFLOP/s each process 307.0 billion" in SOL
    assert "24,128 GPUs and 321.3 billion" in SOL and "27,656" in SOL
    ex8 = run("ex8_cooling_rise")
    assert "40 1.93 0.97 0.48 2.20" in ex8 and "160 7.73 3.87 1.93 8.82" in ex8
    assert "0.97 litres of water a second and 160~kW 3.87" in SOL and "2.20 to 8.82 cubic metres" in SOL


def test_power_bill():
    pb = run("pb_power_bill")
    for text in ("IT 21,588-21,588 MWh, facility 22,667-34,325 MWh", "IT 17,324-19,603 MWh, facility 18,190-31,169",
                 "IT 39,321-39,321 MWh, facility 41,287-62,520", "IT 31,554-35,706 MWh, facility 33,132-56,772",
                 "24.7-28.0M GPU-hours", "peak facility power: 21.9 to 33.2 MW; GPUs alone 11.5 MW"):
        assert text in pb, text
    assert "21,588~MWh from the card's hours and 17,324 to 19,603" in SOL and "31,554 to 35,706" in SOL
    assert "22,667 to 34,325; 18,190 to 31,169; 41,287 to 62,520; 33,132 to 56,772" in SOL
    assert "About 18 to 63~GWh" in SOL and "33 to 43~GWh" in SOL and "21.9 to 33.2~MW" in SOL
