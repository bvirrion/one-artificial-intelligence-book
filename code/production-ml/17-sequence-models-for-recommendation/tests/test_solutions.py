"""Every numerical answer in the solutions file, recomputed. The exercise scripts are
`reference`: they need the cached sessions and models, and train them on a first run."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = (ROOT / "parts/production-ml/solutions/17-sequence-models-for-recommendation.tex")
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    # exercise 1: the rises and the gaps
    rises = [0.4687 - 0.1668, 0.4935 - 0.1798, 0.6890 - 0.4125, 0.7365 - 0.4217]
    assert round(100 * min(rises)) == 28 and round(100 * max(rises)) == 31
    assert round(100 * (0.4125 - 0.1798)) == 23 and round(100 * (0.6890 - 0.4935)) == 20
    assert 4.7 < 100 * (0.7365 - 0.6890) < 5 and round((0.7365 - 0.6890) / 0.0092) == 5
    # exercise 2: a third of the transformer's recall
    assert round(191 / 1852, 3) == 0.103 and round(1 - 0.2813 / 0.4217, 1) == 0.3
    # exercise 4
    assert round(100 * (0.4390 - 0.4217), 1) == 1.7 and round(100 * (0.4390 - 0.4125), 2) == 2.65
    assert round(100 * (0.4390 - 0.4233), 1) == 1.6 and 0.0265 > 2 * 0.0115
    assert round(0.9581 - 0.8848, 3) == 0.073 and round(0.103 * 0.073, 3) == 0.008
    assert round(100 * (0.4271 - 0.4217), 1) == 0.5
    # exercise 6
    assert round(100 * (0.4388 - 0.4194), 1) == 1.9 and round(100 * (0.4388 - 0.3771), 1) == 6.2
    assert round(100 * (0.4194 - 0.3799)) == 4
    # exercise 7
    assert round(0.4217 - 0.1836, 4) == 0.2381 and round(0.4217 - 0.4055, 3) == 0.016
    # exercise 8
    block = 4 * 64 ** 2 + 2 * 11 * 64 + 2 * 64 * 256
    assert (4 * 64 ** 2, 2 * 11 * 64, 2 * 64 * 256, block) == (16_384, 1_408, 32_768, 50_560)
    assert 2 * block == 101_120 and 64 * 1_975 == 126_400 and 2 * block + 126_400 == 227_520
    assert round(100 * 64e6 / (64e6 + 101_120), 1) == 99.8
    # the problem
    assert round(0.278 * (0.9553 - 0.1537), 4) == 0.2228
    assert round(0.722 * (0.2167 - 0.1898), 4) == 0.0194
    assert round(0.2228 + 0.0194, 4) == 0.2422 or round(0.2228 + 0.0194, 4) == 0.2423
    pred = [round(p * (0.9553 - 0.1537) + (1 - p) * (0.2167 - 0.1898), 4) for p in (0.024, 0.163)]
    assert pred == [0.0455, 0.1532]
    assert round(0.163 * (0.7533 - 0.2200), 4) == 0.0869 and round(0.163 * 0.8016, 4) == 0.1307
    order = [round(p * (a - b), 4) for p, a, b in
             ((0.024, 0.9048, 0.9286), (0.163, 0.7533, 0.9633), (0.278, 0.9553, 0.9903))]
    taste = [round((1 - p) * (a - b), 4) for p, a, b in
             ((0.024, 0.2653, 0.2076), (0.163, 0.2433, 0.2012), (0.278, 0.2167, 0.1906))]
    assert order == [-0.0006, -0.0342, -0.0097] and taste == [0.0563, 0.0352, 0.0188]
    assert [round(o + t, 4) for o, t in zip(order, taste, strict=True)] == [0.0557, 0.0010, 0.0091]
    assert round(100 * (0.2807 - 0.2222), 2) == 5.85 and round(100 * (0.2807 - 0.2250), 2) == 5.57
    assert round(100 * (0.4217 - 0.1798), 2) == 24.19 and round(100 * (0.4217 - 0.4125), 2) == 0.92
    # interview question 5
    assert 64 * 10 ** 7 / (64 * 10 ** 7 + 101_120) > 0.999 and math.isclose(64e7, 6.4e8)
    for phrase in ("every model rises by 28 to 31 points", "shrinks from 23 points to 20",
                   "$0.103 \\times 0.073 = 0.008$", "leads the counts by 2.65 points",
                   "$2 \\times 50\\,560 = 101\\,120$", "99.8\\,\\%", "a gain of 5.85 and 5.57 points",
                   "a sum of 0.2423 against the measured 0.2419",
                   "the predicted gains are 0.0455 at $\\pi = 0.024$ and 0.1532 at $\\pi = 0.163$",
                   "$0.163 \\times (0.7533 - 0.2200) = 0.0869$",
                   "The sums, 0.0557, 0.0010 and 0.0091, match the measured 0.0557, 0.0011 and 0.0092",
                   "a drop of 0.2381", "it gains 6.2 points over the range"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "sampled_metric.py": ["best sellers 0.1668 0.4687", "factorisation, folded in 0.1798 0.4935",
                              "item transitions 0.4125 0.6890", "transformer 0.4217 0.7365"],
        "exclude_seen.py": ["held-out items already in their session: 18.6%",
                            "factorisation, folded in 0.1798 0.0815",
                            "item transitions 0.4125 0.2667", "transformer 0.4217 0.2813"],
        "second_order.py": ["seen together in training: 61.3%",
                            "last item 0.4125, last two items 0.3974"],
        "variants.py": ["the chapter's transformer 0.4217 0.3237 0.8848 4.717",
                        "no position embeddings 0.4271 0.3242 0.8953 4.727",
                        "tied input and output embeddings 0.4390 0.3303 0.9581 4.746",
                        "binary loss, one random negative 0.3672 0.2449 0.5183 0.669"],
        "category_rate.py": ["97 sessions with a new item: 11 with it last, 5 with a new item",
                             "0.0 0.4021 0.0000 0.4217", "0.1 0.4021 0.0000 0.4298",
                             "0.3 0.4021 0.0000 0.4168"],
        "more_data.py": ["6,018 0.3799 0.3771", "29,911 0.4125 0.4217", "60,128 0.4194 0.4388"],
        "knockout.py": ["every item in place: 0.4217", "0 0.1836 0.2381", "1 0.4260 -0.0043",
                        "10 0.4228 -0.0011"],
        "serving_flops.py": ["every position and its logits: 2,488,640",
                             "the last position only, from scratch: 1,224,640",
                             "earlier keys and values kept: 227,520",
                             "the output layer's share of that: 55.6%"],
        "order_worth.py": ["0.0 3.6% 2.4% factorisation 0.2222 0.9286 0.2047",
                           "transitions 0.2250 0.9286 0.2076", "transformer 0.2807 0.9048 0.2653",
                           "0.5 16.0% 16.3% factorisation 0.2032 0.2200 0.1999",
                           "transitions 0.3254 0.9633 0.2012", "transformer 0.3265 0.7533 0.2433",
                           "1.0 28.1% 27.8% factorisation 0.1798 0.1537 0.1898",
                           "transitions 0.4125 0.9903 0.1906", "transformer 0.4217 0.9553 0.2167"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
