"""Every numerical answer in the solutions file, recomputed or found in an exercise's
output. The exercise scripts are `reference`: they train the cached dense towers on a
first run and rerun the chapter's retrievers."""
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SOL = ROOT / "parts/production-ml/solutions/18-search-relevance.tex"
SOL = " ".join(SOL.read_text(encoding="utf8").split())


def run(script: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code"), "OMP_NUM_THREADS": "1"}
    out = subprocess.run([sys.executable, script], cwd=HERE / "exercises",
                         capture_output=True, text=True, check=True, env=env)
    return " ".join(out.stdout.split())


def r3(x):
    return round(x + 1e-12, 3)


def test_arithmetic():
    # exercise 1: nine tenths of the saturation at k1 = 1.2
    assert math.isclose(10.8 * 2.2 / (10.8 + 1.2), 0.9 * 2.2) and round(100 / 2.2) == 45
    # exercise 2: the weights of ranks 1 and 20
    assert (1 / (1 + 1), 1 / (1 + 20)) == (1 / 2, 1 / 21) and 1 / 61 > 1 / 80
    # exercise 3: BM25 by hand
    factor = 1.2 * (1 - 0.75 + 0.75 * 30 / 22.50)
    assert math.isclose(factor, 1.5) and round(2 * 2.2 / (2 + factor), 4) == 1.2571
    idf_w, idf_h = math.log(1 + 1664.5 / 336.5), math.log(1 + 1888.5 / 112.5)
    assert (round(idf_w, 4), round(idf_h, 4)) == (1.7828, 2.8784)
    assert 2000 - 336 + 0.5 == 1664.5 and 2000 - 112 + 0.5 == 1888.5
    assert round(2 * 2.2 / (2 + factor) * (idf_w + idf_h), 4) == 5.8599
    f2 = 1.2 * (0.25 + 0.75 * 30 / 22.496)
    assert round(f2, 4) == 1.5002 and round(2 * 2.2 / (2 + f2) * (idf_w + idf_h), 4) == 5.8595
    # exercise 7: interval widths
    assert round(0.140 - 0.019, 2) == 0.12 and round(0.082 - 0.051, 2) == 0.03
    # the problem, part I: the windows
    m = {"bm25": (1.000, 0.462), "dense": (0.235, 1.000), "fusion": (0.961, 0.723),
         "rrf": (0.704, 0.720)}
    (m1, p1), (m2, p2) = m["bm25"], m["dense"]
    fm, fp = m["fusion"]
    assert (r3(fm - fp), r3(1 - 0.235)) == (0.238, 0.765)
    lo, hi = (p2 - fp) / ((p2 - fp) + (fm - m2)), (fp - p1) / ((fp - p1) + (m1 - fm))
    assert (r3(p2 - fp), r3(1.003), r3(fp - p1), r3(0.300)) == (0.277, 1.003, 0.261, 0.3)
    assert (r3(lo), r3(hi)) == (0.276, 0.870) and round(hi - lo, 2) == 0.59
    rm, rp = m["rrf"]
    rlo, rhi = (p2 - rp) / ((p2 - rp) + (rm - m2)), (rp - p1) / ((rp - p1) + (m1 - rm))
    assert r3(rm - rp) == -0.016 and (r3(p2 - rp), r3(rm - m2 + p2 - rp)) == (0.280, 0.749)
    assert (r3(rp - p1), r3(rp - p1 + m1 - rm)) == (0.258, 0.554)
    assert (r3(rlo), r3(rhi)) == (0.374, 0.466) and round(rhi - rlo, 2) == 0.09
    # part II: predictions against the measured mixes
    measured = {0.2: (0.600, 0.863, 0.786, 0.745), 0.8: (0.882, 0.382, 0.894, 0.696)}
    predicted = {0.2: (0.570, 0.847, 0.771, 0.717), 0.8: (0.892, 0.388, 0.913, 0.707)}
    for s in (0.2, 0.8):
        pred = tuple(r3(s * a + (1 - s) * b) for a, b in m.values())
        assert pred == predicted[s]
        assert max(abs(x - y) for x, y in zip(pred, measured[s], strict=True)) <= 0.03 + 1e-9
    assert round(0.4 / math.sqrt(200), 3) == 0.028
    # part III: the cross-products, and s = 0.05
    assert (r3(0.277 * 0.039), r3(0.261 * 0.726)) == (0.011, 0.189)
    assert (r3(1 - fm), r3(fm - m2)) == (0.039, 0.726)
    assert (r3(0.280 * 0.296), r3(0.258 * 0.469)) == (0.083, 0.121)
    assert (r3(1 - rm), r3(rm - m2)) == (0.296, 0.469)
    assert (r3(1 - 0.765 * 0.05), r3(0.723 + 0.238 * 0.05), r3(0.462 + 0.538 * 0.05)) == \
        (0.962, 0.735, 0.489)


SCRIPTS = {
    "stuffing.py": ["301 of 2000", "tf-idf 8.38 0.848", "k1 = 0.3 2.56 1.000",
                    "k1 = 1.2 3.05 1.000", "k1 = 3.0 4.32 0.849", "k1 = 10.0 7.91 0.751"],
    "rrf_k.py": ["1 0.936 1.000 0.996 0.790 0.931", "10 0.850 1.000 0.996 0.776 0.905",
                 "60 0.704 1.000 0.988 0.720 0.853", "200 0.657 1.000 0.987 0.704 0.837"],
    "bm25_by_hand.py": ["document length 30, mean length 22.50", "df 336 tf 2 idf 1.7828",
                        "df 112 tf 2 idf 2.8784", "b = 0.75: 5.8595"],
    "unseen_synonym.py": ["141 paraphrase queries", "0.454 0.116", "1.000 0.392"],
    "fusion_weight.py": ["0.0 0.235 1.000", "0.1 0.514", "0.2 0.780", "0.3 0.961",
                         "0.723 0.919", "0.5 1.000", "0.870", "0.577", "0.557", "0.551",
                         "0.462 0.858"],
    "title_weight.py": ["1.000 1.000 0.973 0.133 0.777", "1.000 1.000 0.971 0.462 0.858",
                        "1.000 1.000 0.974 0.473 0.862"],
    "judgement_noise.py": ["50 0.071 [0.019, 0.140]", "100 0.070 [0.028, 0.121]",
                           "250 0.077 [0.048, 0.110]", "1,000 0.066 [0.051, 0.082]",
                           "0.0 0.858 0.794 0.919 0.853", "0.1 0.821 0.763 0.879 0.817",
                           "0.3 0.740 0.691 0.787 0.723"],
    "rerank.py": ["99.8%", "MRR 0.919 nDCG@10 0.867", "MRR 0.998 nDCG@10 0.925",
                  "0.996", "0.961", "0.723"],
    "query_mix.py": ["0.0 0.445 1.000 0.722 0.719", "0.2 0.600 0.863 0.786 0.745",
                     "0.3 0.625 0.776 0.807 0.742", "0.4 0.670 0.690 0.817 0.701",
                     "0.5 0.718 0.591 0.828 0.683", "0.6 0.806 0.533 0.883 0.713",
                     "0.8 0.882 0.382 0.894 0.696", "1.0 1.000 0.230 0.960 0.710"],
}


@pytest.mark.reference
@pytest.mark.parametrize("script", sorted(SCRIPTS))
def test_scripts(script):
    out = run(script)
    for s in SCRIPTS[script]:
        assert s in out, (script, s)


def test_quoted():
    for s in ("8.38", "0.848", "0.931, 0.905, 0.853 and 0.837", "5.8599", "5.8595",
              "0.454 to 0.116", "1.000 to 0.392", "0.071 on 50", "0.998", "0.276", "0.870",
              "0.374 and 0.466", "0.570, 0.847, 0.771 and 0.717", "0.600, 0.863, 0.786 and 0.745",
              "0.892, 0.388, 0.913 and 0.707", "0.882, 0.382, 0.894 and 0.696"):
        assert s in SOL, s
