"""The numbers the solutions quote, recomputed by their scripts (the slow ones are marked
`reference`), and the hand computations."""
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
EXERCISES = HERE / "exercises"
TEXT = (HERE.parents[2] / f"parts/vision-robotics-science/solutions/{HERE.name}.tex").read_text(
    encoding="utf8")
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", " ".join(TEXT.split()))


def run(script):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(HERE.parents[2] / "code") + os.pathsep + env.get("PYTHONPATH", "")
    out = subprocess.run([sys.executable, script], capture_output=True, text=True,
                         cwd=EXERCISES, check=True, env=env).stdout
    return " ".join(out.split())


SLOW = [
    ("wider.py", ("width 64: accuracy 32.3%", "width 256: accuracy 31.5%",
                  "width 1024: accuracy 31.4%")),
    ("fanout.py", ("fanout 2: 886 nodes a batch", "accuracy 60.0%", "fanout 5: 2,235 nodes",
                   "accuracy 70.5%", "fanout 10: 4,040 nodes", "accuracy 79.8%")),
    ("full_batch.py", ("messages of two layers 32 wide: 0.35 GB",
                       "accuracy on 2,000 unlabelled nodes 89.6%")),
    ("chain.py", ("chain of 5: accuracy 100.0%", "chain of 9: accuracy 100.0%")),
]


def test_ring_feature():
    out = run("ring_feature.py")
    for text in ("smallest ring 6; outputs 0.6643 0.0849 0.9945 -2.1438",
                 "smallest ring 3; outputs -0.4731 -0.0268 3.5414 -2.3775"):
        assert text in out, text


def test_weekend():
    out = run("weekend.py")
    for text in ("communities: second eigenvalue 0.8990, measured shrinking per round 0.8966; "
                 "rounds to shrink by 10: 22",
                 "grid : second eigenvalue 0.9826, measured shrinking per round 0.9729; rounds "
                 "to shrink by 10: 131",
                 "0 long lines: second eigenvalue 0.9948, measured 0.9838; rounds to shrink by 10: 439",
                 "100 long lines: second eigenvalue 0.9529, measured 0.9372; rounds to shrink by "
                 "10: 48"):
        assert text in out, text


@pytest.mark.reference
@pytest.mark.parametrize(("script", "expected"), SLOW)
def test_solution_numbers(script, expected):
    out = run(script)
    for text in expected:
        assert text in out, text


def test_hand_computations():
    assert round(1 / math.sqrt(6), 3) == 0.408 and round(1 / math.sqrt(12), 3) == 0.289
    assert round(1 / 3 + 2 / math.sqrt(6), 2) == 1.15 and round(0.5 + 1 / math.sqrt(6), 3) == 0.908
    d = 6.8
    five, ten = d * (1 - (1 - 1 / d) ** 5), d * (1 - (1 - 1 / d) ** 10)
    assert (round(five, 1), round(ten, 1), round(ten / five, 2)) == (3.7, 5.4, 1.45)
    assert round(128 * (1 + 3.7 + 3.7 ** 2), -2) == 2400 and round(128 * (1 + 5.4 + 5.4 ** 2), -2) == 4600
    assert round(math.log(10) / -math.log(0.899)) == 22
    assert round(2 * 2 * 2e8 * 256 * 4 / 1e9) == 819
    assert round(400 * 128 / 3000) == 17


def test_quoted_in_the_solutions():
    for text in ("32.3\\,\\% at width 64, 31.5\\,\\% at 256 and 31.4\\,\\% at 1\\,024",
                 "886, 2\\,235 and 4\\,040 nodes a batch", "accuracies of 60.0, 70.5 and 79.8\\,\\%",
                 "messages of 0.35\\,GB", "reach 89.6\\,\\%", "100.0\\,\\% for chains of 5 and of 9",
                 "$0.6643$, $0.0849$, $0.9945$, $-2.1438$ against $-0.4731$, $-0.0268$, $3.5414$, $-2.3775$",
                 "$\\lambda_2 = 0.8990$ and a measured shrinking of 0.8966",
                 "with no long line, 0.9948 and 0.9838, 439 rounds; with 100 long lines, 0.9529 and 0.9372, 48 rounds",
                 "$1/\\sqrt{2 \\times 3} = 0.408$", "about 1.45, not 2", "\\approx 820$\\,GB"):
        assert text in SOL, text
