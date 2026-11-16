"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import pytest
from lab import diffusion

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("200 demonstrations, 10\\,000 decisions; 44\\,\\% go over and 56\\,\\% under. The first action going over is $(+0.35, +0.36)$\\,m/s, going under $(+0.34, -0.36)$. The demonstrator succeeds on all 50 test starts",
     "s01_demos", "200 demonstrations, 10000 decisions, images (3, 64, 64); over 44%, under 56% first action going over : (+0.35, +0.36) m/s "
     "first action going under: (+0.34, -0.36) m/s the demonstrator on the 50 test starts: 100% succeed"),
    ("in 44\\,\\% of which the hand goes over the obstacle and in 56\\,\\% under it", "s01_demos", "over 44%, under 56%"),
    ("up at 0.36\\,m/s or down at 0.36", "s01_demos", "(+0.35, +0.36) m/s first action going under: (+0.34, -0.36)"),
    ("Training loss 0.0077; the regressor succeeds in 16\\,\\% of the starts and hits the obstacle in 84\\,\\%", "s02_regress",
     "training loss 0.0077; success 16%, hit the obstacle 84%"),
    ("reaches a training loss of 0.0077 and then drives the hand straight into the obstacle in 84\\,\\% of its tries", "s02_regress",
     "training loss 0.0077; success 16%, hit the obstacle 84%"),
    ("The demonstrator starts at $(+0.36, +0.34)$\\,m/s going over and $(+0.36, -0.34)$ going under. The regressor of seed 0 starts at $(+0.35, -0.00)$ on average, its vertical speed between $-0.07$ and $+0.07$; that of seed 1 at $(+0.35, -0.09)$, between $-0.21$ and $+0.04$; that of seed 2 at $(+0.37, +0.09)$, between $+0.03$ and $+0.14$",
     "s03_average", "demonstrator, over : (+0.36, +0.34) m/s demonstrator, under: (+0.36, -0.34) m/s regressor, seed 0: (+0.35, -0.00) m/s on average; "
     "vertical speed from -0.07 to +0.07 regressor, seed 1: (+0.35, -0.09) m/s on average; vertical speed from -0.21 to +0.04 "
     "regressor, seed 2: (+0.37, +0.09) m/s on average; vertical speed from +0.03 to +0.14"),
    ("the regressor heads right at 0.35\\,m/s, level", "s03_average", "regressor, seed 0: (+0.35, -0.00) m/s"),
    ("The mixture succeeds in 16\\,\\% of the starts and hits the obstacle in 26\\,\\%; 36\\,\\% stop short of the mark and 22\\,\\% push past it. At the first decision it gives the upward mode a weight of 0.42 on average, from 0.39 to 0.46; 0.44 of the demonstrations go over",
     "s04_mixture", "success 16%, hit the obstacle 26%, stopped short 36%, pushed past 22% weight of the upward mode at the first decision: 0.42 on average, "
     "from 0.39 to 0.46 demonstrations going over: 0.44"),
    ("its hits fall from 84 to 26\\,\\%", "s04_mixture", "hit the obstacle 26%"),
    ("Training loss 0.0212; the diffusion policy succeeds in 56\\,\\% of the starts and hits the obstacle in 12\\,\\%", "s05_diffusion",
     "training loss 0.0212; success 56%, hit the obstacle 12%"),
    ("48\\,\\% of the samples go up, with a mean of $(+0.30, +0.36)$\\,m/s and a spread of $(0.07, 0.07)$; 52\\,\\% go down, at $(+0.37, -0.39)$ with a spread of $(0.04, 0.08)$. None has a vertical speed below 0.1\\,m/s in size",
     "s06_samples", "up : 48% of samples, mean (+0.30, +0.36) m/s, spread (0.07, 0.07) down: 52% of samples, mean (+0.37, -0.39) m/s, spread (0.04, 0.08) "
     "samples with |vertical speed| < 0.1 m/s: 0%"),
    ("The diffusion policy hits the obstacle in 12\\,\\% of the starts and succeeds in 56\\,\\%", "s05_diffusion", "success 56%, hit the obstacle 12%"),
    ("One action at a time: success 56\\,\\%, hits 12\\,\\%, 0.92 sign changes per episode. Chunks of 8, executing 4: success 76\\,\\%, hits 22\\,\\%, 0.40 sign changes",
     "s07_chunks", "predict 1, execute 1: success 56%, hit 12%, switches per episode 0.92 predict 8, execute 4: success 76%, hit 22%, switches per episode 0.40"),
    ("But the hits rise from 12 to 22\\,\\%", "s07_chunks", "hit 22%"),
    ("Replanning at every decision with the newest chunk: success 82\\,\\%, hits 14\\,\\%, 0.58 sign changes per episode. With the ensemble: success 84\\,\\%, hits 16\\,\\%, 0.12 sign changes",
     "s08_ensemble", "execute 1 of 8, latest chunk: success 82%, hit 14%, switches per episode 0.58 execute 1 of 8, ensembled: success 84%, hit 16%, "
     "switches per episode 0.12"),
    ("brings the hits back down, to 14\\,\\%", "s08_ensemble", "hit 14%"),
    ("0.12 against 0.92", "s07_chunks", "switches per episode 0.92"),
    ("its success, 84\\,\\% against 82", "s08_ensemble", "ensembled: success 84%"),
    ("Executing 8: success 64\\,\\% with the block in place, 66\\,\\% with it moved. Executing 4: 76 and 78\\,\\%. Executing 1: 82 and 82\\,\\%",
     "s09_replan", "execute 8: success 64% with the block in place, 66% with the block moved execute 4: success 76% with the block in place, "
     "78% with the block moved execute 1: success 82% with the block in place, 82% with the block moved"),
    ("64\\,\\% for $H_a = 8$ against 82\\,\\% for $H_a = 1$", "s09_replan", "execute 1: success 82%"),
    ("Ancestral sampling, 50 steps: success 76\\,\\%, hits 22\\,\\%, 2.01\\,ms per query on this laptop. DDIM with 10 steps: success 2\\,\\%, hits 32\\,\\%, 0.63\\,ms. With 2 steps: success 0\\,\\%, hits 74\\,\\%, 0.34\\,ms",
     "s10_steps", "DDPM, 50 steps: success 76%, hit 22%, 2.01 ms per query DDIM, 10 steps: success 2%, hit 32%, 0.63 ms per query "
     "DDIM, 2 steps: success 0%, hit 74%, 0.34 ms per query"),
    ("Clipped DDIM with 10 steps: success 76\\,\\%, hits 24\\,\\%, 0.66\\,ms per query on this laptop; with 5 steps, 62\\,\\% and 28\\,\\%, 0.51\\,ms; with 2 steps, 0\\,\\% and 76\\,\\%, 0.34\\,ms",
     "s11_clip", "DDIM, 10 steps, clipped: success 76%, hit 24%, 0.66 ms per query DDIM, 5 steps, clipped: success 62%, hit 28%, 0.51 ms per query "
     "DDIM, 2 steps, clipped: success 0%, hit 76%, 0.34 ms per query"),
    ("10 steps do as well as 50 ancestral ones, 76\\,\\%", "s10_steps", "DDPM, 50 steps: success 76%"),
    ("at 2 steps it is back to the regressor: 0\\,\\% success and 76\\,\\% hits", "s11_clip", "DDIM, 2 steps, clipped: success 0%, hit 76%"),
    ("Pictures as taken: training loss 0.0296, success 76\\,\\%, hits 22\\,\\%. Pictures flipped: training loss 0.0297, success 72\\,\\%, hits 22\\,\\%",
     "s12_flipped", "pictures as taken: training loss 0.0296; success 76%, hit 22% pictures flipped: training loss 0.0297; success 72%, hit 22%"),
]


def output(step):
    return " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_figure_data():
    rows = table("success.csv")
    got = {(r["policy"], int(r["seed"])): (float(r["success"]), float(r["hit"])) for r in rows}
    assert [got[("regression", k)][0] for k in range(3)] == [0.16, 0.24, 0.86] and got[("regression", 2)][1] == 0.06
    assert [got[("mixture", k)][0] for k in range(3)] == [0.16, 0.0, 0.42]
    assert [got[("diffusion", k)][0] for k in range(3)] == [0.56, 0.16, 0.04]
    assert [got[("chunked diffusion", k)][0] for k in range(3)] == [0.76, 0.68, 0.74]
    assert got[("regression", 0)] == (0.16, 0.84) and got[("chunked diffusion", 0)] == (0.76, 0.22)   # = s02, s07
    steps = {int(r["steps"]): r for r in table("steps.csv")}
    assert [float(steps[k]["clipped"]) for k in (50, 20, 10, 5, 3, 2)] == [0.74, 0.78, 0.76, 0.62, 0.24, 0.0]
    assert [float(steps[k]["plain"]) for k in (50, 20)] == [0.28, 0.42] and max(float(steps[k]["plain"]) for k in (10, 5, 3, 2, 1)) == 0.02
    first = table("first_actions.csv")
    vy = {g: [float(r["vy"]) for r in first if r["group"] == g] for g in "0123"}
    assert all(len(v) == 200 for v in vy.values())
    assert round(sum(v > 0 for v in vy["0"]) / 200, 2) == 0.44 and min(abs(v) for v in vy["0"]) >= 0.1
    assert max(abs(v) for v in vy["1"]) <= 0.07
    assert round(sum(v > 0 for v in vy["2"]) / 200, 2) == 0.43 and min(abs(v) for v in vy["2"]) >= 0.1
    assert round(sum(v > 0 for v in vy["3"]) / 200, 2) == 0.52 and round(sum(abs(v) < 0.1 for v in vy["3"]) / 200, 2) == 0.01
    for text in ("Regression succeeds in 16, 24 and 86\\,\\%; the mixture in 16, 0 and 42\\,\\%; diffusion one action at a time in 56, 16 and 4\\,\\%; diffusion in chunks in 76, 68 and 74\\,\\%",
                 "it succeeds in 86\\,\\%", "it succeeds in 16 and 4\\,\\%", "it succeeds in 76, 68 and 74\\,\\% of the starts",
                 "Clipped, 50, 20 and 10 steps succeed in 74, 78 and 76\\,\\% of the starts, 5 in 62\\,\\%, 3 in 24\\,\\% and 2 in 0\\,\\%; not clipped, 28\\,\\% at 50 steps, 42\\,\\% at 20 and at most 2\\,\\% at 10 or fewer",
                 "44\\,\\% of them going up and none with a vertical speed below 0.1\\,m/s in size", "within 0.07\\,m/s of level",
                 "the mixture's go up in 43\\,\\% and the denoiser's in 52\\,\\%, with none and 1\\,\\% of them below 0.1\\,m/s in size"):
        assert text in TEX, text


def test_derived_numbers():
    ab = diffusion.cosine_schedule(50).alpha_bar
    assert f"{float(ab[50]):.1e}" == "9.7e-07" and round(math.sqrt(float(ab[50])), 5) == 0.00099
    assert round(0.01 / math.sqrt(float(ab[50]))) == 10
    beta = float(diffusion.cosine_schedule(50).betas[50])
    ddpm = math.sqrt(float(ab[49])) * beta / (1 - float(ab[50]))
    assert round(ddpm, 3) == 0.031 and round(math.sqrt(float(ab[45])), 3) == 0.155 and round(math.sqrt(float(ab[45])) / ddpm) == 5
    assert diffusion.ddim_grid(50, 10)[:2] == [50, 45] and diffusion.ddim_grid(50, 2) == [50, 1]
    assert 56 / 16 > 3 and 100 - 56 - 12 == 32 and 100 - 76 - 22 == 2 and 0.40 < 0.92 / 2
    assert round(0.92 / 0.12) == 8 and round(2.01 / 0.63) == 3 and round(2.01 / 0.66) == 3
    for text in ("$\\bar\\alpha_{50} = 9.7 \\times 10^{-7}$", "$\\sqrt{\\bar\\alpha_{50}} = 0.00099$", "becomes 10 in $\\hat x_0$, ten times the top speed",
                 "multiplies that estimate by 0.031", "$\\sqrt{\\bar\\alpha_{45}} = 0.155$, five times as much", "more than three times as often",
                 "fall from 32\\,\\% to 2\\,\\%", "less than half as often", "an eighth as many reversals", "DDIM is three times as fast",
                 "for a third of the time", "eight times as many as executing the whole chunk"):
        assert text in TEX, text
