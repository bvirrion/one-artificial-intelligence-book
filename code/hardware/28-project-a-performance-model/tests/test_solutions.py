"""The exact numbers chapter 28's solutions quote, rerun: every exercise script and the weekend
problem, and the by-hand exercises as arithmetic. Published inputs; a model."""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/hardware/solutions/28-project-a-performance-model.tex").read_text(
    encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
sys.path.insert(0, str(HERE / "steps"))


def run(name):
    out = subprocess.run([sys.executable, f"exercises/{name}.py"], cwd=HERE, capture_output=True,
                         text=True, check=True, env=dict(os.environ, OMP_NUM_THREADS="1")).stdout
    return " ".join(out.split())


def test_by_hand():
    from lab.perfmodel import megatron_flops
    assert f"{34 / 240:.1%}" == "14.2%" and f"{34 / 160:.2%}" == "21.25%"
    assert "$34 / 240 = 14.2\\,\\%$" in SOL and "$34 / 160 = 21.25\\,\\%$" in SOL
    F = megatron_flops(3072, 2048, 128, 25600, 51200)
    assert f"{F / 1e19:.2f}" == "5.14" and f"{F / (3072 * 163e12):.1f}" == "102.6"
    assert "102.6 seconds" in SOL and "report 122 teraFLOP/s" in SOL


def test_split_links_microbatch():
    ex3 = run("ex3_split")
    assert "swapped: f = 0.56, o = 0.0; held-out rows worst 17.4%" in ex3 and "REJECTED" in ex3
    assert "$f = 0.56$" in SOL and "missed by 17.4\\,\\%" in SOL
    ex4 = run("ex4_links")
    assert "NVLink doubled f = 0.53: 3.6B +7.5%, 18B +3.0%" in ex4 and "1T -11.7%" in ex4
    assert "latencies x10 f = 0.64: 3.6B +14.3%, 18B -28.9%" in ex4
    assert "from $-0.1$ to $+3.0\\,\\%$" in SOL and "to $-28.9\\,\\%$" in SOL
    ex5 = run("ex5_microbatch")
    assert "microbatch of 2: f = 0.57" in ex5 and "310B -11.2%, 1T -15.6%" in ex5
    assert "310B at $-11.2\\,\\%$ and 1T at $-15.6\\,\\%$" in SOL


def test_h100_gpt3_scale_problem():
    ex6 = run("ex6_h100")
    assert "v = 1: f = 0.77; +8.9%, -9.1%, -0.3%" in ex6 and "v = 4: f = 0.52; -2.2%, -4.1%, +5.5%" in ex6
    assert "$f = 0.77$" in SOL and "$f = 0.52$" in SOL
    ex7 = run("ex7_gpt3")
    assert "144.6 TFLOP/s" in ex7 and "145.0 TFLOP/s" in ex7 and "145.2 TFLOP/s" in ex7
    assert "144.6, 145.0 and 145.2" in SOL
    ex8 = run("ex8_scale")
    assert "1,120 GPUs: 99.4 s an iteration, 152.1 TFLOP/s, bubble 7%" in ex8
    assert "6,720 GPUs: 22.0 s an iteration, 114.4 TFLOP/s, bubble 42%" in ex8
    assert "3,360 GPUs: 37.5 s" in ex8 and f"{37.5 / 22.0:.2f}" == "1.70"
    assert "99.4 to 22.0 seconds" in SOL and "152.1 to 114.4" in SOL
    pb = run("pb_report")
    assert "leave-one-out: median 5.4%, worst 17.4%" in pb and "1.7B fitted on the nine others: f = 0.56, error +17.4%" in pb
    assert "Median 5.4\\,\\%, worst 17.4\\,\\%" in SOL
