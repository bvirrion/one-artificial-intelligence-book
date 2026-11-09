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


def test_multipliers(capsys):
    check(run("multipliers", capsys), ["rate 0.20: multipliers +0.80 and -1.00   stalls",
                                       "rate 0.21: multipliers +0.79 and -1.10   diverges",
                                       "rate 0.10: multipliers +0.90 and +0.00   converges"])


def test_line_search(capsys):
    check(run("line_search", capsys), ["formula 0.113109   numerical 0.113109", "= 9.0e-15"])


def test_grams(capsys):
    check(run("grams", capsys), ["k = 2.637e+12", "k = 2.639e+06", "largest curvature 7.711   k = 4.116e+04",
                                 "centred, not scaled: k = 1.237e+10", "scaled, not centred: k = 1.802e+05"])


def test_best_rate(capsys):
    check(run("best_rate", capsys), ["best rate on the grid 0.1818", "(k - 1)/(k + 1) = 0.8182", "at 1/L: 0.9000"])


def test_gradient_bound(capsys):
    check(run("gradient_bound", capsys), ["mu = 0.01881   gradient norm at the stop 0.00198", "= 0.1054   actual 0.1054",
                                          "< 0.01: 647 steps, actual distance 9.97e-03",
                                          "< 0.001: 1133 steps, actual distance 9.99e-04",
                                          "< 0.0001: 1620 steps, actual distance 9.95e-05"])


def test_corr_k(capsys):
    check(run("corr_k", capsys), ["sample correlation 0.5066   k =    3.05", "sample correlation 0.9047   k =   20.00",
                                  "sample correlation 0.9906   k =  211.71"])


def test_newton(capsys):
    check(run("newton", capsys), ["20 steps, 27 evaluations of f", "[3.990000e-01 1.001601e+03]"])


def test_lucky(capsys):
    out = run("lucky", capsys)
    for start, count in (("1.0", 687), ("0.1", 459), ("0.01", 230), ("0.001", 1)):
        check(out, [f"start ({start}, 1): measured {count:>4}   predicted {count:>4}"])


def test_budget(capsys):
    check(run("budget", capsys), ["from (1, 0)    88, from (1, 1)    77", "=     87.4", "=     92.1",
                                  "from (1, 0)   917, from (1, 1)   687", "from (1, 0)  9206, from (1, 1)  5754",
                                  "at 2/(k+1):  4606   (k/4) ln(1/eps) =   4605.2", "k = 1000000, budget 9.21e+06 steps"])
