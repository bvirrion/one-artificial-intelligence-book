"""Every numerical answer in the solutions file, recomputed. Scripts that read BASE or train
dictionaries are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/06-sparse-autoencoders.tex")
               .read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)
OUT = HERE / "outputs"


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True)
    return out.stdout


def test_the_loss_recovered_arithmetic():
    report = (OUT / "s06_report.txt").read_text()
    assert "clean 2.463, SAE spliced in 2.575, site mean-ablated 7.233" in report
    assert round((7.233 - 2.575) / (7.233 - 2.463), 3) == 0.977
    assert round(7.233 - 2.700, 3) == 4.533 and round(4.533 / 4.770, 3) == 0.950
    assert round(2.700 - 2.575, 3) == 0.125 and round(0.977 - 0.950, 3) == 0.027
    assert "$(7.233 - 2.700)/4.770 = 4.533/4.770 = 0.950$" in SOL
    assert round(2.575 - 2.463, 3) == 0.112 and "0.977 recovered is 0.112 nats" in SOL


def test_the_parameter_count():
    from lab.base_model import base_model
    from lab.sae import SAE

    n = sum(p.numel() for p in SAE(128, 1024, k=16).parameters())
    assert n == 263_296 and "$263\\,296$ parameters" in SOL
    base = sum(p.numel() for p in base_model("base")[0].parameters())
    assert base == 942_848 and round(n / base, 2) == 0.28 and "0.28 of BASE's 942\\,848" in SOL
    assert 2048 * 128 * 1024 == 268_435_456 and "268\\,435\\,456" in SOL


def test_the_dead_features_quoted_in_the_interview_answer():
    dead = (OUT / "s09_dead.txt").read_text()
    assert "(51 of 1024)" in dead and "(1 of 1024)" in dead
    assert "an independent start gives 51 dead features of 1\\,024, a tied start 1" in SOL


def test_the_toy_sizes():
    out = run("toy_sizes.py")
    for line in (" 10  0.287      1/17  0.00", " 17  0.133     15/17  0.00",
                 " 20  0.092     16/17  0.00", " 40  0.063     17/17  0.00",
                 " 80  0.039     17/17  0.01"):
        assert line in out
    assert "recovered 1, 15, 16, 17 and 17 of 17; FVU 0.287, 0.133, 0.092, 0.063 and 0.039" in SOL


@pytest.mark.reference
def test_the_firing_frequencies():
    out = run("frequencies.py")
    assert "median firing frequency 0.0120, mean 0.0156" in out
    for n in ("0 to 0 of positions: 1 features", "1e-09 to 0.001 of positions: 1 features",
              "0.001 to 0.01 of positions: 365 features", "0.01 to 0.1 of positions: 653 ",
              "0.1 to 1 of positions: 4 features"):
        assert n in out
    assert "feature 3 0.412, feature 201 0.383, feature 705 0.230" in out
    assert "365 fire on 0.1 to 1\\,\\% of positions, 653 on 1 to 10\\,\\%, and 4 on" in SOL


@pytest.mark.reference
def test_fifty_random_features():
    out = run("ranges50.py")
    assert "features: 50; reading in all ten top contexts: 31" in out
    assert "reading in at least 5 of the middle ten: 2; in none: 30" in out
    assert "mean share of the reading: top ten 0.86, middle ten 0.10" in out
    assert "holds in all ten top contexts for 31" in SOL and "in none of them for 30" in SOL


@pytest.mark.reference
def test_scarce_labels():
    out = run("scarce.py")
    rows = [line.split() for line in out.splitlines()[1:]]
    got = {int(r[0]): tuple(r[1:]) for r in rows}
    assert got[200] == ("0.578", "0.686", "0.609") and got[50] == ("0.599", "0.499", "0.542")
    assert got[32768] == ("0.688", "0.686", "0.693")
    assert "0.686 against 0.578" in SOL and "within 0.007" in SOL
    assert round(0.693 - 0.686, 3) == 0.007


@pytest.mark.reference
def test_steering_ten_features():
    out = run("steer_all.py")
    rows = [line for line in out.splitlines()[1:] if line.strip()]
    assert len(rows) == 10
    tokens = [re.findall(r"'([^']*)'|\"([^\"]*)\"", r) for r in rows]
    pairs = [tuple(a or b for a, b in t[:2]) for t in tokens]
    assert all(len(p) == 2 for p in pairs)
    agree = sum(p[0] == p[1] for p in pairs)
    assert agree == 0 and "They never agree." in SOL
    assert any(r.split()[0] == "683" and "0.023    0.172" in r for r in rows)
    assert "raises \\texttt{ of} from 0.023 to 0.172" in SOL


@pytest.mark.reference
def test_the_frontier():
    out = run("frontier.py")
    got = {}
    for line in out.splitlines()[1:-1]:
        f = line.split()
        key = (int(f[0]), f[1] if f[1] != "L1" else f"L1 {f[2]}")
        got[key] = [float(v) for v in f[-5:]]
    rec = {k: v[-1] for k, v in got.items()}
    for m, vals in ((256, (0.879, 0.922, 0.956, 0.979)), (1024, (0.938, 0.962, 0.977, 0.985)),
                    (4096, (0.959, 0.978, 0.986, 0.991))):
        assert [rec[m, str(k)] for k in (4, 8, 16, 32)] == list(vals)
        assert ", ".join(f"{v:.3f}" for v in vals) in SOL
    assert got[4096, "4"][2] == 0.452 and got[1024, "4"][2] == 0.108 and got[4096, "8"][2] == 0.132
    assert [rec[1024, f"L1 {p}"] for p in ("0.01", "0.03", "0.1", "0.3")] == [
        0.997, 0.989, 0.960, 0.851]
    assert [got[1024, f"L1 {p}"][0] for p in ("0.01", "0.03", "0.1", "0.3")] == [
        230.2, 119.0, 31.9, 7.3]
    spliced = {k: v[3] for k, v in got.items()}
    assert "clean 2.463" in out
    assert round(spliced[1024, "L1 0.01"] - 2.463, 3) == 0.014
    assert round(spliced[4096, "32"] - 2.463, 3) == 0.041
    assert round(spliced[1024, "L1 0.3"] - 2.463, 3) == 0.711
    assert round(spliced[256, "4"] - 2.463, 3) == 0.579
    assert round(rec[4096, "16"] - rec[256, "16"], 3) == 0.030
    assert round(rec[1024, "32"] - rec[1024, "8"], 3) == 0.023
    assert round(rec[4096, "4"] - rec[256, "4"], 3) == 0.080
    assert round(rec[4096, "32"] - rec[256, "32"], 3) == 0.012
    frontier = [k for k, (l0, r) in ((k, (v[0], v[-1])) for k, v in got.items())
                if not any(v[0] <= l0 and v[-1] >= r and (v[0] < l0 or v[-1] > r)
                           for kk, v in got.items() if kk != k)]
    assert sorted(frontier, key=str) == sorted(
        [(4096, "4"), (4096, "8"), (4096, "16"), (4096, "32"), (1024, "L1 0.01")], key=str)
    assert "The frontier is the four 4\\,096-feature dictionaries and L1 at 0.01." in SOL
