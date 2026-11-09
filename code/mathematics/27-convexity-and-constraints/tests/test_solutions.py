"""The numbers the solutions quote, recomputed from the exercise scripts."""
import runpy
from pathlib import Path

EX = Path(__file__).resolve().parents[1] / "exercises"


def run(name, capsys):
    runpy.run_path(str(EX / f"{name}.py"), run_name="__main__")
    return capsys.readouterr().out


def check(out, pieces):
    for piece in pieces:
        assert piece in out, piece


def test_chord(capsys):
    check(run("chord", capsys), ["ln x: chord below the curve: a = 4.941, b = 0.013, t = 0.21, gap 3.125",
                                 "-ln x: no violation", "e^x: no violation", "x^3: chord below",
                                 "max(x, x^2): no violation",
                                 "sqrt|x|: chord below the curve: a = 3.986, b = -0.001, t = 0.24, gap 0.470"])


def test_price(capsys):
    check(run("price", capsys), ["c = 14.0: x = [1. 2. 3.], lambda = 2.0000, f* = 14.00000",
                                 "change of f*: 0.02001; lambda * 0.01 = 0.02000"])


def test_kkt_budget(capsys):
    check(run("kkt_budget", capsys), ["budget 4.0: active [], point [2. 1.], mu []",
                                      "budget 2.25: point [1.625 0.625], mu for the budget 0.7500",
                                      "budget 2.75: point [1.875 0.875], mu for the budget 0.2500",
                                      "budget 3.00: point [2. 1.], mu for the budget 0.0000"])


def test_simplex(capsys):
    check(run("simplex", capsys), ["largest difference from scipy 4.3e-08", "exactly 0: 0.584",
                                   "projection [0.65 0.35 0.   0.  ]"])


def test_maxent_geometric(capsys):
    check(run("maxent_geometric", capsys), ["first terms [0.3333 0.2222 0.1481 0.0988 0.0658]",
                                            "entropy 1.9095 nats; formula (1 + m) ln(1 + m) - m ln m = 1.9095",
                                            "entropy 1.9095"])


def test_svm_dual(capsys):
    check(run("svm_dual", capsys), ["support vectors (mu > 0): [9], mu = [0.6054]", "w = [0.4051 0.6643]",
                                    "smallest margin 1.0000", "primal 0.5 |w|^2 = 0.302687; dual value 0.302687"])


def test_logsumexp(capsys):
    out = run("logsumexp", capsys)
    assert out.count("eigenvalues [0.  ") == 3 and "eigenvalues [-" not in out


def test_water(capsys):
    check(run("water", capsys), ["level 2.1667, powers [1.6667 1.1667 0.1667 0.    ], total rate 2.3196",
                                 "equal split 1.9662", "lambda = 1/level = 0.4615",
                                 "multipliers for p_i >= 0: [0.     0.     0.     0.2115]",
                                 "scipy: powers [1.6667 1.1667 0.1667 0.    ], total rate 2.3196",
                                 "rate changes by 0.004612; lambda * 0.01 = 0.004615",
                                 "P =  10.0: level 4.3750, powers [3.875 3.375 2.375 0.375]",
                                 "dual: largest -2.3196 at lambda = 0.462"])
