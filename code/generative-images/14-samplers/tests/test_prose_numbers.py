"""Each number the prose quotes from a run: the phrase is in the text, and the number is in the output;
the figure captions' claims are recomputed from the CSVs."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "14-samplers"
TEX = " ".join((ROOT / f"parts/generative-images/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)
FIG = ROOT / "figdata/generative-images" / NAME


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


CLAIMS = [
    ("are at distance 0.137 from each other", "s01_baseline", "true samples:          SW 0.137"),
    ("The ancestral sampler scores 0.173, with clusters of 386 to 610 points where the truth has 459 to 535",
     "s01_baseline", "SW 0.173, 8 modes, on a cluster 0.956, 386-610"),
    ("The ancestral sampler scores 0.173, with clusters of 386 to 610 points where the truth has 459 to 535",
     "s01_baseline", "on a cluster 0.991, 459-535"),
    ("returns a cloud of spread 1.16 with no mode found and 13\\,\\% of its points on a cluster; at 10 steps, 5\\,\\%",
     "s02_skip", "0 modes, on a cluster 0.133, 59-81; spread 1.16"),
    ("returns a cloud of spread 1.16 with no mode found and 13\\,\\% of its points on a cluster; at 10 steps, 5\\,\\%",
     "s02_skip", "0 modes, on a cluster 0.054"),
    ("distance 0.299 against 0.286, 92\\,\\% on a cluster both times", "s03_ddim",
     "DDIM,   50 calls: SW 0.299, 8 modes, on a cluster 0.921"),
    ("distance 0.299 against 0.286, 92\\,\\% on a cluster both times", "s03_ddim",
     "DDIM, 1000 calls: SW 0.286, 8 modes, on a cluster 0.921"),
    ("with 76\\,\\% of its points on them", "s03_ddim", "DDIM,   10 calls: SW 0.371, 8 modes, on a cluster 0.764"),
    ("end within $7.2 \\times 10^{-4}$ of each other", "s04_same_marginals", "same noise: 7.2e-04"),
    ("agree to $1.2 \\times 10^{-7}$", "s04_same_marginals", "dx/dsigma = eps: 1.2e-07"),
    ("at 51 calls Heun is already better than Euler at 101, 0.0141 against 0.0164", "s05_euler_heun",
     "Heun  error 0.0141"),
    ("at 51 calls Heun is already better than Euler at 101, 0.0141 against 0.0164", "s05_euler_heun",
     "101 calls: Euler error 0.0164"),
    ("0.283 for Heun at 101 calls", "s05_euler_heun", "Heun  error 0.0044, SW 0.283"),
    ("Heun at 21 calls scores 0.243", "s05_euler_heun", "Heun  error 0.1477, SW 0.243"),
    ("no mode found, 0.1\\,\\% of the points on a cluster", "s05_euler_heun",
     "Heun  error 1.6304, SW 0.994, 0 modes, on a cluster 0.001"),
    ("returns nan for all 4\\,000 points", "s05_euler_heun", "4000 of 4000 nan"),
    ("make 0.29 and 0.36 of summed local error", "s06_time_grid", "summed local error 0.294"),
    ("make 0.29 and 0.36 of summed local error", "s06_time_grid", "summed local error 0.361"),
    ("71\\,\\% of its total above $\\sigma = 1$", "s06_time_grid", "share above sigma 1 0.71"),
    ("48\\,\\% of its total above $\\sigma = 1$", "s06_time_grid", "share above sigma 1 0.48"),
    ("finds five of the eight modes and puts 543 points on one cluster and 3 on another", "s06_time_grid",
     "SW 1.599, 5 modes, on a cluster 0.403, 3-543"),
    ("score a Frechet distance of 2.2 and a sure share of 0.96", "s07_digits", "sure 0.957, Frechet   2.18"),
    ("scores 11.6 and 0.79", "s07_digits", "ancestral, 1000 calls:    sure 0.790, Frechet  11.57"),
    ("DDIM is worse at 1\\,000 calls, 24.9 and 0.74", "s07_digits", "sure 0.737, Frechet  24.90"),
    ("26.7, and degrades slowly to 37.8 at 10 calls and fast below, 70.7 at 5", "s07_digits",
     "sure 0.696, Frechet  70.74"),
    ("26.7, and degrades slowly to 37.8 at 10 calls and fast below, 70.7 at 5", "s07_digits",
     "sure 0.707, Frechet  37.81"),
    ("Heun is last at 11 calls, at 0.994 and 62.2, and first at 101, at 0.283 and 24.1", "s08_crossing",
     " 11 calls, Heun, rho 7       : ring SW 0.994, digits Frechet  62.18"),
    ("Heun is last at 11 calls, at 0.994 and 62.2, and first at 101, at 0.283 and 24.1", "s08_crossing",
     "101 calls, Heun, rho 7       : ring SW 0.283, digits Frechet  24.12"),
    ("0.249 and 20.5 at 11 calls", "s08_crossing",
     " 11 calls, respaced ancestral: ring SW 0.249, digits Frechet  20.48"),
    ("the ring from 0.324 to 0.184, the digits from 30.0 to 18.9", "s09_eta_sweep",
     "eta 0.00, 20 calls: ring SW 0.324, digits Frechet  29.99"),
    ("the ring from 0.324 to 0.184, the digits from 30.0 to 18.9", "s09_eta_sweep",
     "eta 1.00, 20 calls: ring SW 0.184, digits Frechet  18.90"),
    ("four threads change only rounding, $2.4 \\times 10^{-7}$", "s10_determinism", "four threads: 2.38e-07"),
    ("another fresh noise moves points by up to 4.23", "s10_determinism", "largest gap 4.23e+00"),
    ("The two DDIMs agree to $1.4 \\times 10^{-5}$", "s11_lab", "ours against lab.diffusion: 1.4e-05"),
    ("scores 0.284 and 91.5\\,\\% on a cluster, against 0.283 and 92.2\\,\\%", "s11_lab",
     "Heun in t, 100 calls: SW 0.284, 8 modes, on a cluster 0.915"),
    ("scores 0.284 and 91.5\\,\\% on a cluster, against 0.283 and 92.2\\,\\%", "s11_lab",
     "SW 0.283, 8 modes, on a cluster 0.922"),
]


@pytest.mark.parametrize("phrase,step,line", CLAIMS)
def test_claim(phrase, step, line):
    assert phrase in TEX
    assert line in out(step)


def rows(name):
    return list(csv.DictReader((FIG / name).open()))


def test_calls_caption():
    r = rows("calls.csv")
    last = r[-1]
    assert last["calls"] == "999" and float(r[0]["heun"]) > 100
    assert all(0.284 <= round(float(last[k]), 3) <= 0.286 for k in ("ddim", "euler", "heun"))
    anc = [float(x["ancestral"]) for x in r if int(x["calls"]) >= 101]
    assert 0.15 <= min(anc) and round(max(anc), 2) <= 0.18 and float(last["floor"]) == 0.1369


def test_grid_caption():
    r = rows("grid.csv")
    uni = [float(x["err_uniform"]) for x in r]
    rho = [float(x["err_rho"]) for x in r]
    assert max(uni) == uni[18] == 0.06941 and float(r[18]["sigma_uniform"]) == 0.1857
    assert round(max(uni), 3) == 0.069 and {round(rho[12], 3), round(rho[13], 3)} == {0.067, 0.071}
    assert sorted(rho)[-2:] == [rho[12], rho[13]]
    assert float(r[12]["sigma_rho"]) == 1.7406 and float(r[13]["sigma_rho"]) == 1.0124
    assert uni[-1] == rho[-1] == 0.00006
    assert float(r[17]["sigma_rho"]) == 0.0667 and float(r[18]["sigma_rho"]) == 0.0275


def test_sure_caption():
    r = rows("sure.csv")
    eta0 = [float(x["eta0"]) for x in r]
    eta1 = [float(x["eta1"]) for x in r]
    assert 0.69 <= min(eta0) and max(eta0) <= 0.75
    assert eta1[0] < eta0[0] and all(a > b for a, b in zip(eta1[1:], eta0[1:], strict=True))
    assert max(eta1) == eta1[5] == 0.8414 and r[5]["calls"] == "200"
