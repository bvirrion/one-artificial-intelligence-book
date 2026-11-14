"""What ch. 3 relies on without a trained model: CI checks this. BLEU on the chapter's hand examples, token F1 and the
normaliser, the pass@k estimator against simulation, the micro and macro averages, and the digit share."""
import math
import random
import sys
from pathlib import Path

import pytest
from lab.harness import Item, normalise, token_f1

STEPS = Path(__file__).resolve().parents[1] / "steps"
sys.path.insert(0, str(STEPS))
from bleu import bleu, ngrams  # noqa: E402


def test_bleu_on_the_hand_examples():
    ref = "the sum of 47 and 38 is 85"
    assert bleu([ref.replace("85", "86")], [ref]) == pytest.approx(0.5 ** 0.25)
    assert bleu([ref], [ref]) == 1.0 and bleu(["85"], [ref]) == 0.0 and bleu(["the sum is 85"], [ref]) == 0.0
    assert bleu(["the sum is 85"], [ref], n_max=2) == pytest.approx(math.exp(-1) * math.sqrt(2 / 3))
    assert bleu(["a b c"], ["a b c"], n_max=4) == 0.0  # no 4-gram in a three-word corpus
    assert sum((ngrams("a b b b".split(), 1) & ngrams("a b c".split(), 1)).values()) == 2  # clipped


def test_token_f1_and_normalise():
    def f1(reply, target):
        return token_f1().grade(Item("x", "", target), reply).score

    assert f1("sevel felt", "seven span felt") == pytest.approx(0.4)
    assert f1("layer lakes lakes lakes", "layer lakes lava") == pytest.approx(4 / 7)
    assert f1("summer metals draws", "summer draws metals") == 1.0  # a bag of words
    assert normalise("-25") == normalise("25") and normalise("the") == normalise("a") == ""


def test_passk_estimator_is_unbiased_and_the_plugin_is_low():
    rng = random.Random(0)
    p, n, k, runs = 0.2, 5, 5, 20000
    truth = 1 - (1 - p) ** k
    est = plug = 0.0
    for _ in range(runs):
        c = sum(rng.random() < p for _ in range(n))
        est += 1 - math.comb(n - c, k) / math.comb(n, k)
        plug += 1 - (1 - c / n) ** k
    assert abs(est / runs - truth) < 0.01 and plug / runs < truth - 0.05


def test_micro_and_macro_from_the_printed_family_scores():
    counts = [600, 300, 50, 50, 50, 50]
    a, b = [1.00, 0.91, 0.72, 1.00, 0.64, 0.74], [1.00, 0.87, 0.80, 1.00, 0.70, 0.72]

    def micro(s):
        return sum(x * n for x, n in zip(s, counts, strict=True)) / sum(counts)

    assert micro(a) > micro(b) and sum(a) / 6 < sum(b) / 6
    assert round(sum(a) / 6, 3) == 0.835 and round(sum(b) / 6, 3) == 0.848


def test_digit_share_aligns_from_the_units():
    from family import digit_share

    assert digit_share("12345", "12345") == 1.0 and digit_share("2345", "12345") == 0.8
    assert digit_share("12346", "12345") == 0.8 and digit_share("", "85") == 0.0
