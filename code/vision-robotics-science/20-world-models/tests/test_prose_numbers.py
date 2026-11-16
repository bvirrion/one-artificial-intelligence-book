"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("One step ahead, the model is close to exact: 0.0028 a pixel", "s02_pixels",
     "1 steps ahead: error 0.0028, sharpness 1.00 (true 1.00)"),
    ("by 10 steps, at 0.058, it is worse than drawing nothing at all, 0.044", "s02_pixels",
     "10 steps ahead: error 0.0582"),
    ("At 20 steps, 0.064, it is approaching the score of a picture from another episode, 0.075",
     "s02_pixels", "for scale: a blank picture scores 0.0444, another episode's picture 0.0751"),
    ("21 minutes", "s03_latent", "{'reward': 0.019, 'picture': 20.282, 'prediction': 46.084} 21 min"),
    ("0.937 for the cosine of the angle", "s04_probe",
     "R^2 of a linear probe: cos 0.937, sin 0.946, speed 0.901"),
    ("0.0087, 0.0162, 0.0249 and 0.0525 for the deterministic model; 0.0069, 0.0170, 0.0283 and "
     "0.0481 for the stochastic one", "s05_stochastic",
     "stochastic : error 1, 5, 10, 20 steps ahead 0.0069, 0.0170, 0.0283, 0.0481"),
    ("Random torques score $-874$", "s06_plan", "random torques: mean -874.1"),
    ("over the last 20 of its 100 steps, the reward averages $-0.05$ a step", "s06_plan",
     "its last 20 steps, mean reward: -0.05 -0.05 -0.04 -0.05 -0.05"),
    ("a correlation of 0.97", "s07_exploit", "predicted return -72.8, real -74.3; correlation 0.97"),
    ("But a fifth of the plans are overrated by more than 10, and the worst by 22.7", "s07_exploit",
     "overrated by more than 10: 21% of plans; worst gap 22.7"),
    ("round 1, 220 episodes: $-513.1$", "s08_refit",
     "round 1: 220 episodes, swing-up return -513.1 (worst -558.6)"),
    ("The actor swings the rod up too, at $-443$ against the planner's $-369$", "s09_dream",
     "actor: swing-up return -442.7, 0.4 s planner: swing-up return -369.1, 27.9 s"),
    ("imagined rollouts returning $-89.2$", "s09_dream",
     "actor trained in 2.0 min; imagined return per rollout -89.2"),
    ("their spread grew from the untrained encoder's 0.0046 to 2.65, and with the variance term to "
     "23.7", "s10_no_pictures",
     "untrained encoder: latent spread 0.0046, probe R^2 cos 0.75 sin 0.78 speed 0.10"),
    ("$R^2$ of 0.99, 0.99 and 0.05", "s10_no_pictures",
     "latent : prediction loss 3108.04862, latent spread 2.6485, probe R^2 cos 0.99 sin 0.99 "
     "speed 0.05"),
    ("worse than random torques at $-874$", "s11_distract",
     "variance : probe R^2 cos 0.83 sin 0.87 speed 0.02; swing-up -931.0"),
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
    rows = {int(r["k"]): r for r in table("horizon.csv")}
    assert [rows[k]["pixels"] for k in (1, 5, 10, 20)] == ["0.0028", "0.0269", "0.0582", "0.0640"]
    assert [rows[k]["stochastic"] for k in (1, 5, 10, 20)] == ["0.0069", "0.0170", "0.0283", "0.0481"]
    assert all(float(rows[k]["pixels"]) > float(rows[k]["deterministic"]) for k in range(5, 21))
    plans = table("exploit.csv")
    promised = np.array([float(r["promised"]) for r in plans])
    real = np.array([float(r["real"]) for r in plans])
    assert len(plans) == 200 and round(promised.mean(), 1) == -72.8 and round(real.mean(), 1) == -74.3
    assert round(float(np.corrcoef(promised, real)[0, 1]), 2) == 0.97
    assert round(float((promised - real).max()), 1) == 22.7
    assert (FIG / "frames.png").exists()
