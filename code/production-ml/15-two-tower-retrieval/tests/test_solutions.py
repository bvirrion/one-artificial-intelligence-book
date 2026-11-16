"""Every numerical answer in the solutions file, recomputed. Scripts that train a model are `reference`."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = " ".join((ROOT / "parts/production-ml/solutions/15-two-tower-retrieval.tex").read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises", capture_output=True, text=True,
                         check=True, env=env)
    return " ".join(out.stdout.split())


def test_arithmetic():
    user = 2001 * 32 + (32 + 10) * 64 + 64 + 64 * 32 + 32
    item = 2000 * 32 + 10 * 8 + (32 + 8 + 2) * 64 + 64 + 64 * 32 + 32
    assert (user, item) == (68_864, 68_912)
    assert round(100 * 64_032 / user) == 93 and round(100 * 64_000 / item) == 93
    assert 10 ** 7 * 32 == 320_000_000 and 320_000_000 * 4 / 1e9 == 1.28 and 80 + 2752 + 2080 == 4912
    assert round(0.2618 - 0.2460, 3) == 0.016 and 73_964 // 2048 == 36 and 73_964 // 512 == 144
    assert round(100 * 100_694 / 37_916_856, 2) == 0.27
    assert round(0.3937 - 0.3374, 4) == 0.0563
    assert round(100 * math.e ** 2 / (math.e ** 2 + 1999 / math.e), 1) == 1.0
    sizes = [514] * 92 + [513] * 52
    assert sum(sizes) == 73_964 and sum(s * (s - 1) for s in sizes) == 37_916_856
    q, q2 = 1429 / 73_964, 19 / 73_964
    assert round(732_543 / 72_535, 2) == 10.10 and round(512.64 * q, 2) == 9.90 and round(1 / (1 - q), 3) == 1.020
    assert round(513 / 73_963, 5) == 0.00694 and round(512.64 / 73_964, 5) == 0.00693
    assert round(math.log(512 * q), 2) == 2.29 and round(512 * q, 2) == 9.89 and round(1 - (1 - q) ** 512, 5) == 0.99995
    assert round(math.log(1 - (1 - q2) ** 512), 2) == -2.09 and round(math.log(512 * q2), 2) == -2.03
    assert round(1 - (1 - q2) ** 512, 3) == 0.123 and round(-3.95 + 11.21, 2) == 7.26
    assert 92 * 514 * 513 == 24_258_744 and 52 * 513 * 512 == 13_658_112 and 73_964 == 144 * 513 + 92
    for phrase in ("a ratio of 10.10", "$(B - 1)\\, q_j = 9.90$", "$1/(1 - q_j) = 1.020$", "a ratio of 0.00694",
                   "$(B - 1)\\, q_j = 0.00693$", "$\\log(B q_j) = \\log 9.89 = 2.29$", "$\\log p_j = -2.09$",
                   "$\\log(B q_j) = -2.03$", "7.26", "= 24\\,258\\,744 + 13\\,658\\,112 = 37\\,916\\,856$",
                   "$-0.95$, $-0.90$, $-0.86$ and $-0.75$", "0.99995"):
        assert phrase in SOL, phrase
    for phrase in ("$100\\,694/37\\,916\\,856 = 0.27\\,\\%$", "$10^7 \\times 32 = 320$ million", "1.28\\,GB",
                   "$2\\,001 \\times 32 = 64\\,032$", "$(32 + 10) \\times 64 + 64 = 2\\,752$", "in all 68\\,864",
                   "in all 68\\,912", "4\\,912", "only 36 steps", "the 5.6 points", "1.6 points",
                   "$e^2/(e^2 + 1\\,999 e^{-1})$, 1.0\\,\\%", "92 batches of 514 and 52 of 513"):
        assert phrase in SOL, phrase


@pytest.mark.reference
def test_scripts():
    expect = {
        "partial_correction.py": ["0.00 0.1083 0.097 0.119 0.2641 1.000", "0.25 0.2522 0.389 0.119 0.2803 0.934",
                                  "0.50 0.3470 0.591 0.109 0.2778 0.634", "0.75 0.3800 0.671 0.097 0.2636 0.440",
                                  "1.00 0.3933 0.716 0.079 0.2486 0.334"],
        "against_als.py": ["full softmax 0.2625 [0.2492, 0.2763]", "in-batch, logQ 0.2618 [0.2482, 0.2748]",
                           "popularity 0.1812"],
        "batch_size.py": ["128 in-batch 0.1096 -0.93", "128 in-batch, logQ 0.3937 0.01", "512 in-batch 0.1083 -0.90",
                          "2048 in-batch 0.1012 -0.91", "2048 in-batch, logQ 0.3886 -0.06"],
        "streaming_frequency.py": ["log exact: 0.846", "streamed estimate recall at 50 0.2994, decile 1 0.499, "
                                   "deciles 2-10 0.106"],
        "own_item.py": ["logQ, own item masked recall at 50 0.3945, decile 1 0.717, deciles 2-10 0.081"],
        "mixed_negatives.py": ["0 0.3933 0.716 0.079 0.2486", "128 0.3928 0.718 0.077 0.2496",
                               "512 0.3935 0.721 0.075 0.2476"],
        "temperature.py": ["0.02 0.3952 0.723 0.076 0.2460 -0.95", "0.05 0.3933 0.716 0.079 0.2486 -0.90",
                           "0.10 0.3942 0.722 0.076 0.2487 -0.86", "0.20 0.3918 0.724 0.069 0.2487 -0.75"],
        "popularity_tax.py": ["144 batches of 513 to 514: 92 of 514", "37,916,856",
                              "positives 1429, q = 1.93e-02, in-batch negatives 732,543, full-softmax 72,535",
                              "positives 19, q = 2.57e-04", "chance in a batch of 512 0.123",
                              "positives 1, q = 1.35e-05, in-batch negatives 513, full-softmax 73,963",
                              "items with a positive: 1,984; log q from -11.21 to -3.95"],
        "align_spaces.py": ["mean cosine with yesterday's 0.887", "today's queries, today's items recall at 50 0.3937",
                            "today's queries, yesterday's items recall at 50 0.0426",
                            "rotated queries, yesterday's items recall at 50 0.3374"],
    }
    for script, frags in expect.items():
        out = run(script)
        for frag in frags:
            assert frag in out, (script, frag)
