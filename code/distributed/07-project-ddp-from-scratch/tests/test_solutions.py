"""Every number the solutions print, recomputed along the printed path, and the scripts' outputs they quote."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/distributed/solutions/07-project-ddp-from-scratch.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)  # without the generated links


def script(name, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / name), *args], capture_output=True, text=True, check=True,
                          cwd=HERE, env={**os.environ, "OMP_NUM_THREADS": "1"}).stdout


def test_exercise_1():
    text = script("wire_bytes.py")
    assert "37,376 parameters; one gradient frame is 149,512 bytes" in text
    assert "4 ranks: rank 0 receives 448,536 bytes" in text and "8 ranks: rank 0 receives 1,046,584" in text
    assert 2 * 149_512 == 299_024 and 2 * 448_536 == 897_072 and 63 * 149_512 == 9_419_256 and "9\\,419\\,256" in SOL


def test_exercise_2():
    import struct
    assert struct.pack("!q", 300) == b"\x00\x00\x00\x00\x00\x00\x01," and struct.pack("!i", 5) == b"\x00\x00\x00\x05"


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_3():
    text = script("same_as_eight.py")
    hashes = re.findall(r"weights ([0-9a-f]{12})", text)
    assert len(hashes) == 2 and hashes[0] == hashes[1] == "c5be0cbea548" and "c5be0cbea548" in SOL
    torch.manual_seed(0)
    g = torch.randn(1_000_000) * torch.exp(torch.randn(1_000_000) * 5)
    total = g.clone()
    for _ in range(3):
        total += g
    assert torch.equal(total / 4, g)


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_4():
    text = script("orders.py")
    counts = [int(c) for c in re.findall(r"differs from rank order in\s+(\d+)", text)]
    assert sorted(counts)[1:] == [4547, 5874, 8040, 8451, 8664] and "distinct results: 6 of 6 orders" in text
    assert "16,654 values differ, by at most 2.8e-09" in text and "4\\,547 to 8\\,664" in SOL


def test_exercise_6():
    text = script("accept_timeout.py")
    assert "rank 0: PeerLost: ranks [2] did not connect within 2 s" in text and "rank 1: PeerLost: connection closed" in text


def test_exercise_7():
    text = script("mutants.py")
    lines = text.splitlines()
    assert lines[0].count("PASS") == 4
    assert "against one FAIL, twice PASS" in lines[1] and "1.6e-03" in lines[1] and round(1.6e-3 / 1e-5) == 160
    assert "twice FAIL" in lines[2] or "twice PASS" in lines[2]  # a race: see the reference test in test_behaviour
    assert "against one FAIL" in lines[3] and "windows FAIL" in lines[3] and "2.3e-01" in lines[3]


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_exercise_8():
    text = script("first_step.py")
    assert "largest first-step difference 2.8e-06 at weight 29,516" in text
    assert "one process -3.428e-08, four ranks -3.446e-08" in text and "8,758 of 37,376" in text
    slope = 3e-3 * 1e-8 / (3.44e-8 + 1e-8) ** 2
    assert round(slope, -3) == 15_000 and abs(slope * 1.8e-10 - 2.8e-6) < 2e-7
    assert abs(3e-3 / (4 * 1e-8) - 7.5e4) < 1


def test_problem():
    text = script("drift_law.py")
    assert "rms ~ 1.6e-08 + 1.8e-10 x step" in text
    assert "1e-06 near step 5,390" in text and "1e-05 near step 54,686" in text
    u = 2.0**-24
    assert round(62 * u * 1e-2, 9) == 3.7e-8 and round(3.7e-8 / 2.8e-9) == 13
    assert round(1.2e-7 / 3.2e-8, 2) == 3.75 and "grows by 3.75" in SOL and round(6**0.5, 1) == 2.4
    assert round(1.6e-8 + 1.8e-10 * 6000, 7) == 1.1e-6 and round(2.1e-6 / 7.4e-8) == 28 and round(1.8e-6 / 1.2e-7) == 15
