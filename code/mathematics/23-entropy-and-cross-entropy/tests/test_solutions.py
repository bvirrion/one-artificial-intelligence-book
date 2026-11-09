"""The numbers the solutions quote, recomputed from the exercise scripts."""
import math
import runpy
import warnings
from pathlib import Path

import pytest

EX = Path(__file__).resolve().parents[1] / "exercises"


def run(name, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def check(out, pieces):
    for piece in pieces:
        assert piece in out, piece


def test_units(capsys):
    check(run("units", capsys), ["2.9650 nats = 1.2877 decimal digits", "26: 4.7004 bits = 3.2581 nats",
                                 "50: 5.6439 bits = 3.9120 nats"])


def test_prefix(capsys):
    check(run("prefix", capsys), ["prefix code: False", "010: ['ac', 'ba']", "0100: ['aca', 'baa']",
                                  "prefix code: True", "010: ['ab']", "0100: ['aba']"])


def test_dice(capsys):
    check(run("dice", capsys), ["one die 2.5850   the pair 5.1699   the sum 3.2744", "the sum: 1.8955"])


def test_kraft(capsys):
    check(run("kraft", capsys), ["Huffman: Kraft sum 1.000000   mean length 4.3049   longest 15",
                                 "Shannon: Kraft sum 0.692253   mean length 4.8357   longest 17",
                                 "shorter: 0, longer: 38"])


def test_minimiser(capsys):
    out = run("minimiser", capsys)
    check(out, ["best q on the grid 0.300, loss there 0.6109", "best q on the grid 0.800, loss there 0.5004"])
    assert float(out.split("largest gap ")[1].split()[0]) < 1e-5
    assert 0.6109 == pytest.approx(-(0.3 * math.log(0.3) + 0.7 * math.log(0.7)), abs=5e-5)


def test_words(capsys):
    out = run("words", capsys)
    check(out, ["50316 words, 7251 different; entropy 9.6509 bits per word", "1.6186 bits"])
    assert 9.6509 * 50316 / 300000 == pytest.approx(1.6186, abs=5e-5)


def test_softmax_grad(capsys):
    out = run("softmax_grad", capsys)
    assert float(out.split("central difference: ")[1].split()[0]) < 1e-9
    check(out, ["loss at z = 0 with 10 classes: 2.3026", "naive loss at large logits: inf", "with log-sum-exp: 1000.0"])


def test_grouping(capsys):
    check(run("grouping", capsys), ["H(1/2, 1/3, 1/6) = 1.459148", "H(2/3, 1/3) / 2 = 1.459148",
                                    "sum of merged weights 4.3049   Huffman mean length 4.3049",
                                    "sum of weight x H(split) 4.2776   H 4.2776",
                                    "costliest merge: 0.0179 bits lost, weight 1.0000, split entropy 0.9821"])


def test_dyadic():
    p = [0.5, 0.25, 0.125, 0.125]
    h = -sum(q * math.log2(q) for q in p)
    assert h == pytest.approx(sum(q * len(c) for q, c in zip(p, ["0", "10", "110", "111"], strict=True)))
    assert math.log2(1 / 0.9) == pytest.approx(0.152, abs=5e-4)


def test_telegraph(capsys):
    out = run("telegraph", capsys)
    check(out, ["H = 1.1568", "{'A': 1, 'B': 3, 'C': 4} mean 1.7000", "{'C': '00', 'B': '01', 'A': '1'}",
                "1.3000 bits per symbol   gap 0.1432", "1.1650 bits per symbol   gap 0.0082",
                "1.1753 bits per symbol   gap 0.0186", "1.1639 bits per symbol   gap 0.0071",
                "1.1659 bits per symbol   gap 0.0091", "1.1620 bits per symbol   gap 0.0052",
                "H(p, q) = 1.1955", "blocks of 1: 1.3000", "blocks of 3: 1.1990", "blocks of 6: 1.2238",
                "35198 bits, 1.1733 per symbol", "10 000 blocks: 0.0054"])


def test_telegraph_by_hand():
    h = -(0.7 * math.log2(0.7) + 0.2 * math.log2(0.2) + 0.1 * math.log2(0.1))
    assert h == pytest.approx(1.1568, abs=5e-5)
    assert 0.5 + 0.125 + 0.0625 == 0.6875
    pair = 0.49 * 1 + 2 * 0.14 * 3 + 2 * 0.07 * 4 + 0.04 * 4 + 0.02 * 5 + 0.02 * 6 + 0.01 * 6
    assert pair == pytest.approx(2.33) and pair / 2 == pytest.approx(1.1650)
    cross = -(0.7 * math.log2(0.6) + 0.2 * math.log2(0.3) + 0.1 * math.log2(0.1))
    assert cross == pytest.approx(1.1955, abs=5e-5)
    assert cross - h == pytest.approx(0.0387, abs=5e-5)
    assert 1.2 / math.log(2) == pytest.approx(1.731, abs=5e-4)
