"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "13-the-sde-view"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("a grid solves to $4 \\times 10^{-5}$", "s04_fokker_planck", "grid 3.6e-05"),
    ("with its weights to the third decimal", "s06_reverse", "left share 0.701 (truth 0.700)"),
    ("2.26, 9.03 and 25.5", "s01_brownian", "sum of |steps|  25.54"),
    ("2.26, 9.03 and 25.5", "s01_brownian", "sum of |steps|   2.26"),
    ("from 0.51 to 0.04", "s01_brownian", "sum of squared steps 1.003 (sd 0.507)"),
    ("from 0.51 to 0.04", "s01_brownian", "sum of squared steps 1.000 (sd 0.044)"),
    ("its variance at $t = 1$ is 0.093 where it should be 0.865", "s03_step_size",
     "n   10: variance at t = 1 0.09293 (exact 0.8647)"),
    ("0.0087 with 100 steps and 0.00087 with 1\\,000", "s03_step_size", "n 1000: variance at t = 1 0.00087"),
    ("order 1.71, 1.47, 1.28, 1.16, 1.09, 1.04", "s03_step_size", "the chain's own 0.00699; order 1.71"),
    ("order 1.71, 1.47, 1.28, 1.16, 1.09, 1.04", "s03_step_size", "the chain's own 0.00011; order 1.04"),
    ("a million paths measure $\\mathbb{E}[x^2]$ to $\\pm 0.002$", "s03_step_size", "(+- 0.0019)"),
    ("then wanders between 0 and 0.005", "s03_step_size", "dt 1/64 : simulated weak error 0.0054"),
    ("The particles' histogram is 0.035 to 0.042 away", "s04_fokker_planck", "histogram 0.035"),
    ("The particles' histogram is 0.035 to 0.042 away", "s04_fokker_planck", "histogram 0.042"),
    ("blows up to values of $10^{83}$", "s04_fokker_planck", "smallest value -2.6e+83"),
    ("differ by 0.0005 at step 500", "s05_vp_ve", "k =  500: DDPM 0.0786, VP SDE at t = k / 1000 0.0791"),
    ("1.03 at $t = 0.5$ and 1.00 at $t = 1$", "s05_vp_ve", "VP, t = 0.5: variance    1.028"),
    ("variance 1.49 at $t = 0.5$ and 100 at $t = 1$", "s05_vp_ve", "VE, t = 0.5: variance    1.492"),
    ("The simulated 100.5 against an exact 101.4", "s05_vp_ve", "variance  100.467 (exact  101.387)"),
    ("0.701 on the left, a mean of $-0.253$, and an $L^1$ distance of 0.028 against 0.026", "s06_reverse",
     "left share 0.701 (truth 0.700), mean -0.253 (truth -0.250), L1 0.028"),
    ("0.701 on the left, a mean of $-0.253$, and an $L^1$ distance of 0.028 against 0.026", "s06_reverse",
     "mean -0.256 (truth -0.250), L1 0.026"),
    ("a mean of $1.8 \\times 10^5$ and a standard deviation of $3.9 \\times 10^7$, every point beyond 6",
     "s07_wrong_sign", "mean +179310.685"),
    ("a mean of $1.8 \\times 10^5$ and a standard deviation of $3.9 \\times 10^7$, every point beyond 6",
     "s07_wrong_sign", "1.000 beyond 6, sd 3.86e+07"),
    ("gives a standard deviation of 212", "s07_wrong_sign", "0.976 beyond 6, sd 212"),
    ("within the histogram floor, 0.041 and 0.038", "s08_pf_ode", "exact marginal at t = 0.5: 0.038"),
    ("shares 0.701 and 0.700, distances 0.026 and 0.030", "s08_pf_ode",
     "at t = 0: left share 0.700 (truth 0.700), mean -0.248 (truth -0.250), L1 0.030"),
    ("the SDE's end points differ by up to 3.96", "s08_pf_ode", "differ by up to 3.957"),
    ("every start below $+0.522$ ends on the left mode", "s09_paths", "largest start ending left +0.522"),
    ("31\\,\\% of the starts below 0.524 end on the right and 69\\,\\%", "s09_paths",
     "starts below 0.524 ending right 0.310, above it ending left 0.691"),
    ("swaps half of all neighbour pairs", "s09_paths", "out of order at t = 0: 1012 of 2000"),
    ("0.959 on a cluster against 0.923 for the ODE", "s10_learned", "SDE, 1000 steps: 8 of 8 modes, on a cluster 0.959"),
    ("loses more when cut to 100 steps, 0.935", "s10_learned", "SDE,  100 steps: 8 of 8 modes, on a cluster 0.935"),
    ("0.923 to 0.916", "s10_learned", "ODE,  100 steps: 8 of 8 modes, on a cluster 0.916"),
    ("the SDE's heaviest cluster has 597 points and the ODE's 578", "s10_learned", "420 487 532 597"),
    ("the SDE's heaviest cluster has 597 points and the ODE's 578", "s10_learned", "437 578 573 491"),
    ("a median gap of 0.002 on the line and 0.014 on the ring", "s11_likelihood", "median gap 0.002, 0 above 5"),
    ("a median gap of 0.002 on the line and 0.014 on the ring", "s11_likelihood", "median gap 0.014, 0 above 5"),
    ("a median gap of 0.35, and four points of the 1\\,000 off by more than 5, which pull the mean down to "
     "$-0.857$ against $-0.329$", "s11_likelihood",
     "ring, learned    : mean log p, ODE -0.857, truth -0.329; median gap 0.354, 4 above 5"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def test_derived():
    assert [round(math.sqrt(2 * n / math.pi), 2) for n in (8, 128, 1024)] == [2.26, 9.03, 25.53]
    assert round(math.exp((0.1 + 9.95) / 2)) == 152  # about 150
    assert round(math.sqrt(2 * 100 ** 2 / 100000), 2) == 0.45
    assert round(float(math.sqrt(2) * 0 + 0.0004 / 2), 4) == 0.0002  # dx^2 / g^2 with g^2 = 2


def test_paths_caption():
    rows = list(csv.DictReader((FIG / "paths.csv").open()))
    end = rows[-1]
    ode = [float(end[f"ode{i}"]) for i in range(12)]
    assert ode == sorted(ode) and ode[0] < 0 < ode[-1]
    sde = [float(end[f"sde{i}"]) for i in range(12)]
    assert sde != sorted(sde)


def test_weak_caption():
    rows = list(csv.DictReader((FIG / "weak.csv").open()))
    last = [r for r in rows if r["simulated"] != "nan"][-1]
    assert float(last["simulated"]) == 7e-06 and abs(float(last["dt"]) - 1 / 256) < 1e-6
    assert "$\\Delta t = 1/256$, $7 \\times 10^{-6}$" in TEX
    chain = [float(r["chain"]) for r in rows]
    assert round(math.log2(chain[-2] / chain[-1]), 1) == 1.0
