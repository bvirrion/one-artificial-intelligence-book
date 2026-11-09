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


def test_conditioning(capsys):
    check(run("conditioning", capsys), ["easy: cond(X)^2 1.201e+00   cond(X^T X) 1.201e+00",
                                        "Longley: cond(X)^2 2.361e+19   cond(X^T X) 2.384e+19",
                                        "Filip: cond(X)^2 3.126e+30   cond(X^T X) 1.407e+23",
                                        "largest eigenvalue 5.179554e+19   smallest eigenvalue -1.894e+03",
                                        "Longley: Cholesky factor of the computed X^T X found",
                                        "Filip: Cholesky fails: Matrix is not positive definite"])


def test_mgs(capsys):
    check(run("mgs", capsys), ["classical: largest entry of Q^T Q - I 1.0e+00, digits -0.04",
                               "modified: largest entry of Q^T Q - I 1.0e-07, digits 4.92",
                               "householder: largest entry of Q^T Q - I 6.7e-16, digits 8.10"])


def test_exact_residual(capsys):
    check(run("exact_residual", capsys), ["floats:  residual SD 3.348010492040022e-03",
                                          "exact:   residual SD 3.348010513247705e-03",
                                          "|B_k x^k| over the data: 4.987e+06; sum of terms, typical: 0.872"])


def test_rcond(capsys):
    check(run("rcond", capsys), ["1.0e+00 6.1e-03 9.1e-05 2.1e-06 8.8e-08 4.5e-09 2.6e-10 1.4e-11 6.9e-13 2.4e-14 5.7e-16",
                                 "rcond  1e-10: rank  7, digits -0.01, residual SD 4.728021e-03",
                                 "rcond  1e-13: rank  9, digits -0.04, residual SD 3.889144e-03",
                                 "rcond  1e-14: rank 10", "rcond  1e-15: rank 10",
                                 "rcond  5e-16: rank 11, digits  5.66, residual SD 3.351331e-03",
                                 "rcond   None: rank 10, digits -0.03, residual SD 3.883978e-03"])


def test_basis(capsys):
    check(run("basis", capsys), ["x: condition 1.77e+15, qr then back to powers of x: digits 8.10",
                                 "x - mean: condition 1.26e+05, qr then back to powers of x: digits 13.34",
                                 "(x - mean)/sd: condition 1.15e+04, qr then back to powers of x: digits 13.46",
                                 "Legendre on [-1, 1]: condition 5.12e+00, qr then back to powers of x: digits 14.06"])


def test_ridge(capsys):
    check(run("ridge", capsys), ["lambda 0e+00: LinAlgError: Singular matrix",
                                 "lambda 1e-12: B1  82.2918, B7  75.0878, sum  157.3796",
                                 "lambda 1e-08: B1  78.6894, B7  78.6892, sum  157.3786, residual SD 304.8541",
                                 "lambda 1e-04: B1  73.6871, B7  73.6871, sum  147.3741, residual SD 304.8694",
                                 "one copy only: B1 157.3796"])


def test_perturb(capsys):
    check(run("perturb", capsys), ["median 2.84 digits, worst 2.20, best 4.06", "[0.203 0.202 0.223]"])


def test_refine(capsys):
    check(run("refine", capsys), ["Longley: digits after 0..5 corrections 7.38 12.24 11.73 11.58 11.81 11.25",
                                  "one correction: 11.27",
                                  "Filip: digits after 0..5 corrections -0.02 -0.03 -0.03 -0.03 -0.03 -0.03",
                                  "one correction: -0.01"])


def test_squaring(capsys):
    check(run("squaring", capsys), ["condition 4.000200e+04", "ratio 4.000200e+04",
                                    "eps 1e-07: cond(X) 1.414e+07", "stored as 1.00000000000001, its rank 2",
                                    "eps 1e-08: cond(X) 1.414e+08, cond(X)^2 2.000e+16, "
                                    "computed X^T X has 1 + eps^2 stored as 1.0, its rank 1",
                                    "Longley,  raw columns: log10 k  9.69; rule: qr   6.31, normal  -3.37",
                                    "Longley, unit columns: log10 k  4.64; rule: qr  11.36, normal   6.73",
                                    "Longley, measured: qr 10.90, normal 7.38",
                                    "Filip,  raw columns: log10 k 15.25; rule: qr   0.75, normal -14.49",
                                    "Filip, unit columns: log10 k  9.72; rule: qr   6.28, normal  -3.43",
                                    "Filip, measured: qr 8.10, normal -0.02"])
