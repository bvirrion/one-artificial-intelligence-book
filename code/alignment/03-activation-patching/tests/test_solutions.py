"""Every numerical answer in the solutions file, recomputed. Scripts that read cached weights are `reference`."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/alignment/solutions/03-activation-patching.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", SOL)


def run(script: str, *args: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True,
                         text=True, check=True)
    return out.stdout


def test_the_shares_of_exercise_1():
    assert round(14.70 + 8.61, 2) == 23.31 and round(14.12 + 8.61, 2) == 22.73
    assert round(22.73 / 23.31, 3) == 0.975 and round(13.44 / 23.31, 3) == 0.577
    assert "$(14.12 + 8.61)/23.31 = 22.73/23.31 = 0.975$" in SOL and "$(4.83 + 8.61)/23.31 = 13.44/23.31 = 0.577$" in SOL


def test_the_sums_of_exercise_6_and_the_chance_of_exercise_4():
    assert round(0.15 + 0.58, 2) == 0.73 and round(0.15 + 0.56, 2) == 0.71
    assert "0.73 by denoising and 0.71 by noising" in SOL
    assert 8 / 200 == 1 / 25 and "about one in 25" in SOL


@pytest.mark.reference
def test_single_pairs():
    out = run("single_pairs.py")
    assert "resid.0  assistant  0.77   0.25   1.06               14" in out
    assert "resid.0  end       -0.00  -0.07   0.08              200                 8" in out
    assert "resid.1  end       -0.00  -0.05   0.06              200                 4" in out
    assert "resid.2  end       -0.00  -0.06   0.04              200                 1" in out
    assert "resid.0  word 1     0.24  -0.02   0.70" in out
    assert "lowest at resid.1, assistant: ('function', 'rain'), 0.25" in out


@pytest.mark.reference
def test_noise_scale():
    rows = [line.split() for line in run("noise_scale.py").splitlines()[1:]]
    assert rows == [["1", "-0.99", "-0.08", "0.27", "0.97"], ["3", "-4.37", "0.17", "0.36", "0.96"],
                    ["10", "-6.38", "0.30", "0.32", "0.93"]]


@pytest.mark.reference
def test_head_pairs():
    out = run("head_pairs.py")
    for row in ("head.0.0                              0.15            0.15",
                "head.0.2                              0.58            0.56",
                "head.0.0 + head.0.2                   0.77            0.76"):
        assert row in out


@pytest.mark.reference
def test_repeat_task():
    out = run("repeat_task.py")
    assert out.startswith("527 words")
    assert " 7 ' a'         0.95     0.32     0.32     0.29     0.00" in out
    assert "12 '<|assis'    0.00     0.59     0.60     0.64     1.00" in out


@pytest.mark.reference
def test_path_blocks():
    out = run("path_blocks.py")
    for row in ("last position: 0.58", "through mlp.0 only:        0.56", "through blocks 1-3 only:   0.01",
                "through block 1 only:   0.01", "through block 2 only:   0.00", "through block 3 only:   0.00",
                "straight to the output:    -0.00"):
        assert row in out


@pytest.mark.reference
def test_locate():
    out = run("locate.py")
    assert "replaced word logit diff  2 sites, 0.99 [0.97, 1.01]: attn.0@13, mlp.0@9" in out
    assert "replaced word probability 1 sites, 0.84 [0.80, 0.88]: attn.0@13" in out
    assert "noised word   log p       1 sites, 0.96 [0.93, 0.97]: attn.0@13" in out
    assert "noised word   probability 1 sites, 0.89 [0.84, 0.92]: attn.0@13" in out
    out = run("locate.py", "0.9")
    assert "replaced word probability 2 sites, 0.99 [0.98, 1.00]: attn.0@13, attn.3@13" in out
    assert "noised word   probability 2 sites, 0.98 [0.96, 1.00]: attn.0@13, attn.3@13" in out
