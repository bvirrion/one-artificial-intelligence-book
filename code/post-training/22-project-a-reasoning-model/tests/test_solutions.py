"""Every numerical answer in the solutions file, recomputed. The three exercise scripts read the
cached runs or compute in closed form, so all are fast once the runs are cached."""
import math
import subprocess
import sys
from pathlib import Path

import pytest
from lab.base_model import base_model
from lab.reasoner import prompt_ids, reply
from lab.reasoning import AddTask

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/post-training/solutions/22-project-a-reasoning-model.tex")
               .read_text(encoding="utf8").split())


def run(script: str) -> str:
    out = subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True,
                         text=True, check=True, cwd=HERE)
    return " ".join(out.stdout.split())


def logit(s):
    return math.log(s / (1 - s))


def test_token_counts():
    _, tok = base_model("base")
    assert len(prompt_ids(tok, AddTask(13, 51, 2), "spaced")) == 13
    assert len(prompt_ids(tok, AddTask(13, 15, 2), "spaced")) == 12
    assert len(prompt_ids(tok, AddTask(47, 85, 2), "spaced")) == 13
    assert {len(prompt_ids(tok, AddTask(a, b, 2))) for a, b in ((13, 51), (13, 15))} == {10}
    assert "13 ids" in SOL and "12 ids" in SOL and "10 ids" in SOL


def test_longest_worked_replies():
    _, tok = base_model("base")
    assert len(tok.encode(reply(AddTask(99, 99, 2), "worked"))) == 19 < 24
    assert len(tok.encode(reply(AddTask(999, 999, 3), "worked"))) == 29 < 36
    assert "$7 + 9 + 3 = 19$" in SOL and "$7 + 9 + 9 + 4 = 29$" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_zero_advantage():
    out = run("zero_adv.py")
    assert "mean reward 0.83, if every sum had that chance 0.22, measured 0.36" in out
    assert "mean reward 0.88, if every sum had that chance 0.34, measured 0.46" in out
    assert "0.22 to 0.34 of the time; the log measures 0.36 to 0.46" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_intervals():
    out = run("intervals.py")
    assert "BASE final sampled 0.860 0.870 0.885" in out
    assert "random weights final sampled 0.910 0.930 0.885" in out
    assert round((0.86 + 0.87 + 0.885) / 3, 3) == 0.872
    assert round((0.91 + 0.93 + 0.885) / 3, 3) == 0.908
    assert round(math.sqrt(2 * 0.022**2 / 3), 3) == 0.018
    assert round(2 * 0.89 * 0.11 / 0.02**2) == 490
    for text in ("0.872 and 0.908, a gap of 0.036", "\\approx 0.018", "\\approx 490"):
        assert text in SOL, text


def test_greedy_and_sampled_model():
    assert round((194 * 0.80 + 6 * 0.30) / 200, 3) == 0.785 and 194 / 200 == 0.97
    assert "$(194 \\times 0.80 + 6 \\times 0.30)/200 = 0.785$" in SOL


@pytest.mark.reference  # exact rounding or training digits: they differ on CI's processors
def test_transfer():
    out = run("transfer.py")
    for text in ("rate per 1,000 samples: 0.402 0.280 0.269; median 0.280",
                 "rate per 1,000 samples: 0.610 0.566 0.733; median 0.610",
                 "rate per 1,000 samples: 0.605 0.889 0.659; median 0.659",
                 "rate per 1,000 samples: 0.393 0.240 0.173; median 0.240",
                 "over BASE, addition, 2 digits: 2.18", "over POCKET, addition, 3 digits: 0.36"):
        assert text in out, text
    assert round(logit(0.6) - logit(0.5), 2) == 0.41 and round(logit(0.95) - logit(0.85), 2) == 1.21
    start = logit(0.36)
    assert round(start, 2) == -0.58
    assert round(0.61e-3 * 6400, 2) == 3.90 and round(0.61e-3 * 12800, 2) == 7.81
    assert round(1 / (1 + math.exp(-(start + 3.904))), 2) == 0.97
    assert round(1 / (1 + math.exp(-(start + 7.808))), 3) == 0.999
    for text in ("0.402, 0.280 and 0.269", "2.18 for three digits", "0.36 for the units digit",
                 "predicted scores of 0.97 and 0.999", "medians of 0.84 and 0.93"):
        assert text in SOL, text


def test_constants_ratio():
    assert round(2.70 / 0.60, 1) == 4.5
    assert "factor of 4.5 between 2.70 and 0.60" in SOL
