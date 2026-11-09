"""Every numerical answer in the solutions file, recomputed."""
import itertools
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/deep-learning/solutions/14-debugging-a-network.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / "parts/deep-learning/14-debugging-a-network.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script)], capture_output=True, text=True,
                          check=True).stdout


def test_weekend_problem():
    text = run("triage.py")
    for line in ("ladder          mean cost  321.3   per bug [627, 203, 201, 202, 627, 1, 203, 201, 627]",
                 "cheapest first  mean cost  232.8", "train first     mean cost  424.1",
                 "random order    mean cost  349.7",
                 "best order      mean cost  190.1   gradients, look, train, test, first loss, one batch",
                 "worst order     mean cost  530.0   one batch, train, test, look, first loss, gradients"):
        assert line in text, line
    table = [line.split()[-5:] for line in text.splitlines()[1:10]]
    counts = [sum(row[i] == "flag" for row in table) for i in range(5)]
    assert counts == [1, 2, 3, 2, 8]
    assert "``Train, test'' flags 8 of the 9 bugs" in SOL and "``gradients'' three" in SOL
    assert "$1 + 200 + 1 + 1 + 424 = 627$" in SOL and 1 + 200 + 1 + 1 + 424 == 627
    assert "$1 + 1 + 1 + 200 + 424 = 627$ steps, 203 more than one training run: 48\\,\\% extra" in SOL
    assert round(203 / 424, 2) == 0.48 and round(203 / 100_000 * 100, 1) == 0.2
    assert "$320 + 2 \\times 52 = 424$" in SOL and 10 * math.ceil(2000 / 64) == 320
    assert "$156/3 = 52$" in SOL and 10_000 // 64 == 156 and 156 // 3 == 52
    assert "131.2 fewer than the ladder's order, about 41\\,\\% less" in SOL
    assert round(321.3 - 190.1, 1) == 131.2 and round((321.3 - 190.1) / 321.3, 2) == 0.41
    assert "$5! = 120$ orders" in SOL and len(list(itertools.permutations(range(5)))) == 120
    assert "for 201 steps instead of 202" in SOL
    assert "the ladder's order, 349.7 for a random order and 190.1 for the best order" in SOL


def test_exercises_3_and_8():
    text = run("count_params.py")
    assert "registered True :  269322 parameters" in text and "registered False:  203530 parameters" in text
    assert "mat1 and mat2 must have the same dtype, but got Double and Float" in text
    assert 784 * 256 + 256 == 200_960 and 256 * 256 + 256 == 65_792 and 256 * 10 + 10 == 2_570
    assert 200_960 + 65_792 + 2_570 == 269_322 and 269_322 - 65_792 == 203_530
    assert "269\\,322 in all" in SOL and "$269\\,322 - 65\\,792 = 203\\,530$" in SOL
    assert "but got Double and Float" in SOL


@pytest.mark.reference
def test_exercise_8_dependency():
    text = run("dependency.py")
    assert "flatten(1)         output shape (8, 10)   inputs reached by example 0's loss: [0]" in text
    assert "view(784, -1).t()  output shape (8, 10)   inputs reached by example 0's loss: [0, 1, 2, 3, 4, 5, 6, 7]" in text


@pytest.mark.reference
def test_exercises_1_and_4():
    text = run("first_loss.py")
    firsts = [float(line.split()[4]) for line in text.splitlines() if line.startswith("seed")]
    spreads = [float(line.split()[7]) for line in text.splitlines() if line.startswith("seed")]
    assert firsts == [2.306, 2.285, 2.306, 2.310, 2.305] and min(spreads) == 0.043 and max(spreads) == 0.099
    assert "output layer zeroed 2.3026" in text and "ln 1000 = 6.9078" in text
    assert "their spread is 0.043 to 0.099" in SOL and "the furthest loss, 2.285" in SOL
    assert "Why is the first loss 2.285 to 2.310" in TEX
    text = run("adam_ratio.py")
    assert "Adam 0.001 step 0: 0.weight 4.5e-02 (lr*g/w 3.8e-05)  2.weight 2.5e-02 (lr*g/w 1.9e-05)  4.weight 2.6e-02" in text
    assert "SGD 0.1 step 0: 0.weight 3.8e-03 (lr*g/w 3.8e-03)  2.weight 1.9e-03 (lr*g/w 1.9e-03)" in text
    assert "$10^{-3}\\sqrt{2\\,352} = 0.048$" in SOL and round(1e-3 * math.sqrt(3 * 784), 3) == 0.048
    assert "$10^{-3}\\sqrt{768} = 0.028$" in SOL and round(1e-3 * math.sqrt(3 * 256), 3) == 0.028
    assert "4.5, 2.5 and $2.6\\times10^{-2}$" in SOL


@pytest.mark.reference
def test_exercise_2():
    text = run("one_batch_sizes.py")
    for line in ("healthy  batch   2: loss after 25, 100, 200 steps 0.0000 0.0000 0.0000",
                 "healthy  batch  64: loss after 25, 100, 200 steps 0.2706 0.0009 0.0004",
                 "healthy  batch 512: loss after 25, 100, 200 steps 0.5518 0.0195 0.0025",
                 "detached batch   2: loss after 25, 100, 200 steps 0.2260 0.0045 0.0016",
                 "detached batch  64: loss after 25, 100, 200 steps 1.5605 0.1966 0.0246",
                 "detached batch 512: loss after 25, 100, 200 steps 1.5857 0.4614 0.1365"):
        assert line in text, line
    assert "the detached one 0.0016 after 200" in SOL and "stops at 0.0246 and the healthy one reaches 0.0004" in SOL
    assert "0.1365 against 0.0025" in SOL


@pytest.mark.reference
def test_exercises_5_6_7():
    text = run("with_sgd.py")
    for line in ("healthy       lr 0.01   loss at epochs 1 5 10:     2.205     0.807     0.556   test 0.763",
                 "healthy       lr 0.001  loss at epochs 1 5 10:     2.296     2.130     1.601   test 0.586",
                 "no zero_grad  lr 0.01   loss at epochs 1 5 10:     2.887    32.027    44.920   test 0.100",
                 "no zero_grad  lr 0.001  loss at epochs 1 5 10:     2.232     2.956     3.225   test 0.100",
                 "raw pixels    lr 0.01   loss at epochs 1 5 10:  6619.383     2.302     2.302   test 0.100",
                 "raw pixels    lr 0.001  loss at epochs 1 5 10:     6.559     0.685     0.441   test 0.768"):
        assert line in text, line
    assert "to 76.3\\,\\%, and too slowly at 0.001, to 58.6\\,\\%" in SOL
    assert "climbs to 32.0 by epoch 5 and 44.9 by epoch 10" in SOL and "from 2.23 to 3.23" in SOL
    assert "the loss is 6\\,619 in the first epoch" in SOL and "lands where training works, 76.8\\,\\%" in SOL
    assert "while the healthy one reaches 76\\,\\%" in TEX
    text = run("per_batch_lr.py")
    assert "rate at batches 0, 5, ..., 40: 0.00100 0.00050 0.00000 0.00050 0.00100 0.00050 0.00000 0.00050 0.00100" in text
    assert "per epoch, T_max 10    last rate 0.000000   test 0.806" in text
    assert "per batch, T_max 10    last rate 0.001000   test 0.761" in text
    assert "per batch, T_max 320   last rate 0.000000   test 0.800" in text
    assert "$\\cos 32\\pi = 1$" in SOL and math.cos(32 * math.pi) == pytest.approx(1)
    assert "smoothly to 0 and scores 80.0\\,\\%" in SOL and "spread over 80.4 to 80.7\\,\\%" in SOL


def test_per_bug_costs_follow_from_the_flags():
    """A mutant cost rule that charges every check, flagged or not, gives the same mean for every order."""
    costs = {"first loss": 1, "look": 1, "gradients": 1, "one batch": 200, "train, test": 424}

    def cost(order, flagged, stop=True):
        total = 0
        for check in order:
            total += costs[check]
            if stop and check in flagged:
                return total
        return total

    raw = {"first loss", "gradients"}
    ladder = ("first loss", "one batch", "gradients", "look", "train, test")
    assert cost(ladder, raw) == 1 and cost(ladder, {"train, test"}) == 627 and cost(ladder, {"look"}) == 203
    every = [statistics.mean(cost(o, f, stop=False) for f in (raw, {"look"})) for o in itertools.permutations(costs)]
    assert len(set(every)) == 1
