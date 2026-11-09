"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest
from lab.rl_control import Reacher2

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("Doing nothing costs 1\\,180 per episode, and acting at random a little more", "s01_swing_up", "no torque -1180.3"),
    ("Doing nothing costs 1\\,180 per episode, and acting at random a little more", "s01_swing_up", "random torque -1207.6"),
    ("The controller costs 145.", "s01_swing_up", "swing, then hold -144.8"),
    ("holds the rod from step 70", "s01_swing_up", "step 70: angle -3.4 degrees"),
    ("its first swing falls short", "s01_swing_up", "step 40: angle 58.0 degrees, speed 0.12"),
    ("PPO stays near $-1\\,200$ for 20\\,000 steps", "s02_ppo", "after 20,800 steps: -1171.5"),
    ("is at $-80$ to $-210$ only from about 70\\,000 on", "s02_ppo", "after 68,800 steps: -192.2"),
    ("is at $-80$ to $-210$ only from about 70\\,000 on", "s02_ppo", "after 78,400 steps: -208.1"),
    ("is at $-80$ to $-210$ only from about 70\\,000 on", "s02_ppo", "after 88,000 steps: -80.2"),
    ("From $-1\\,445$ to $-173$ in 8\\,000 steps", "s03_ddpg", "after 2,000 steps: -1445.2"),
    ("From $-1\\,445$ to $-173$ in 8\\,000 steps", "s03_ddpg", "after 8,000 steps: -172.9"),
    ("$Q$ is 72 to 706 above the truth", "s04_bias", "2,000 -1445.2 -31.7 -737.8 706.1"),
    ("$Q$ is 72 to 706 above the truth", "s04_bias", "6,000 -313.6 -67.3 -139.8 72.4"),
    ("the true values start near $-740$", "s04_bias", "-737.8"),
    ("by 0.4 to 20", "s04_bias", "12,000 -172.8 -37.4 -37.8 0.4"),
    ("by 0.4 to 20", "s04_bias", "18,000 -177.5 -19.7 -39.5 19.8"),
    ("below the truth at every checkpoint, by 8 to 19", "s05_twin", "12,000 -171.2 -47.0 -27.9 -19.1"),
    ("below the truth at every checkpoint, by 8 to 19", "s05_twin", "20,000 -170.6 -31.2 -22.8 -8.4"),
    ("the policy had slipped to $-448$", "s05_twin", "10,000 -447.8 -65.8 -155.1 89.3"),
    ("$-447$ at 6\\,000 steps", "s06_td3", "6,000 -447.0"),
    ("Then $-167$ to $-184$, with a dip to $-439$ at 12\\,000", "s06_td3", "10,000 -183.5"),
    ("Then $-167$ to $-184$, with a dip to $-439$ at 12\\,000", "s06_td3", "16,000 -167.3"),
    ("Then $-167$ to $-184$, with a dip to $-439$ at 12\\,000", "s06_td3", "12,000 -439.0"),
    ("$Q$ ends 5 to 12 below the truth", "s06_td3", "18,000 -171.5 -46.0 -41.3 -4.7"),
    ("$Q$ ends 5 to 12 below the truth", "s06_td3", "20,000 -172.1 -43.0 -31.1 -11.8"),
    ("At $a = 0.99$ the true density is 2.0; the uncorrected one says 0.04", "s07_squash", "0.99 1.970 2.002 0.040"),
    ("is 0.67 at $\\sigma = 1$ and $-10.9$ at $\\sigma = 10$", "s07_squash", "std 1.0: squashed 0.670"),
    ("is 0.67 at $\\sigma = 1$ and $-10.9$ at $\\sigma = 10$", "s07_squash", "std 10.0: squashed -10.906"),
    ("The plain form gives $-\\infty$ at $u = 10$", "s07_squash", "u = 10.0: -inf -18.6137"),
    ("From $-1\\,630$ to $-171$ in 6\\,000 steps", "s08_sac", "after 2,000 steps: -1629.6"),
    ("From $-1\\,630$ to $-171$ in 6\\,000 steps", "s08_sac", "after 6,000 steps: -171.0"),
    ("$\\alpha$ falls from 1 to 0.19 in 3\\,000 steps", "s09_auto_alpha", "3,000 -1083.4 0.195"),
    ("The return reaches $-169$, and dips to $-416$ at the end", "s09_auto_alpha", "7,000 -169.4"),
    ("The return reaches $-169$, and dips to $-416$ at the end", "s09_auto_alpha", "10,000 -415.6"),
    ("From $-76$ to $-27$ to $-31$", "s10_reacher", "1,000 -76.1"),
    ("From $-76$ to $-27$ to $-31$", "s10_reacher", "7,000 -27.1"),
    ("From $-76$ to $-27$ to $-31$", "s10_reacher", "9,000 -31.2"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def runs(body, algo, column):
    return [float(r[column]) for r in table("summary.csv") if r["body"] == body and r["algo"] == algo]


def test_histogram_within_three_percent():
    rows = [line.split() for line in (OUT / "s07_squash.txt").read_text(encoding="utf8").splitlines()[3:9]]
    worst = max(abs(float(r[1]) / float(r[2]) - 1) for r in rows)
    assert 0.02 < worst < 0.03 and "to within 3\\%" in TEX


def test_bias_caption():
    assert "DDPG's critic is 7.2 to 9.7 too high on every seed, and TD3's 0.7 to 5.7 too low" in TEX
    assert (min(runs("pendulum", "ddpg", "late_gap")), max(runs("pendulum", "ddpg", "late_gap"))) == (7.2, 9.7)
    assert (max(runs("pendulum", "td3", "late_gap")), min(runs("pendulum", "td3", "late_gap"))) == (-0.7, -5.7)


def test_returns_caption():
    assert "TD3 starts last: $-909$ at 5\\,000 steps, against $-180$ and $-195$" in TEX
    row = next(r for r in table("returns_pendulum.csv") if r["steps"] == "5000")
    assert (row["td3"], row["ddpg"], row["sac"]) == ("-908.9", "-179.9", "-194.5")


def test_alpha_caption():
    assert "stays within 0.43 of it after that, while $\\alpha$ keeps falling, to 0.054 and 0.032" in TEX
    for body, target, start in (("pendulum", -1, 4000), ("reacher", -2, 6000)):
        rows = [r for r in table(f"alpha_{body}.csv") if int(r["steps"]) >= start]
        assert max(abs(float(r["entropy"]) - target) for r in rows) <= 0.43
        assert abs(float(next(r for r in table(f"alpha_{body}.csv") if int(r["steps"]) == start - 1000)["entropy"]) - target) > 0.1
    assert table("alpha_pendulum.csv")[-1]["alpha"] == "0.054" and table("alpha_reacher.csv")[-1]["alpha"] == "0.032"


def test_timings_in_the_interview_answer():
    ppo, sac = runs("pendulum", "ppo", "seconds"), runs("pendulum", "sac", "seconds")
    assert (min(ppo), max(ppo), min(sac), max(sac)) == (21, 31, 72, 83)
    assert "100\\,000 PPO steps took 21 to 31 seconds of one core and 20\\,000 SAC steps 72 to 83" in SOL
    assert round(np.mean(ppo) / 100, 2) == 0.24 and round(np.mean(sac) / 20, 1) == 3.8
    assert "about 0.24 against 3.8 milliseconds a step, on average" in SOL
    assert round(np.mean(sac) / 20 / (np.mean(ppo) / 100)) == 16 and "about sixteen times as much computer time" in TEX


def test_reacher_holding_still():
    env, totals = Reacher2(), []
    for seed in range(100):
        env.reset(seed)
        totals.append(sum(env.step([0.0, 0.0])[1] for _ in range(50)))
    assert round(np.mean(totals), 1) == -83.3 and "Holding still earns $-83.3$" in TEX


def test_largest_pendulum_cost():
    assert math.pi**2 + 0.1 * 64 + 0.001 * 4 == pytest.approx(16.27, abs=0.01) and "costs of up to 16 per step" in TEX


def test_steps_ratio_to_ppo():
    assert round(70_000 / 8_000) == 9 and "about a ninth of what PPO needed" in TEX


def test_what_five_seeds_can_say():
    for body, low, high in (("pendulum", -176.0, -166.9), ("reacher", -36.4, -25.1)):
        finals = [v for a in ("ddpg", "td3", "sac") for v in runs(body, a, "final")]
        assert (min(finals), max(finals)) == (low, high)
    assert "between $-176.0$ and $-166.9$, and all fifteen reacher runs between $-36.4$ and $-25.1$" in TEX
    td3, ddpg = runs("pendulum", "td3", "at_5000"), runs("pendulum", "ddpg", "at_5000")
    assert max(td3) < min(ddpg) and (min(td3), max(td3), min(ddpg), max(ddpg)) == (-1013.3, -655.9, -433.3, -178.2)
    assert "$-1\\,013$ to $-656$ at 5\\,000 steps on its five seeds, against $-433$ to $-178$" in TEX
    assert max(runs("reacher", "td3", "at_5000")) >= min(runs("reacher", "ddpg", "at_5000"))
    assert all(g > 0 for g in runs("pendulum", "ddpg", "late_gap")) and all(g < 0 for g in runs("pendulum", "td3", "late_gap"))
    seconds = {(b, a): runs(b, a, "seconds") for b in ("pendulum", "reacher") for a in ("ddpg", "sac")}
    assert [(min(v), max(v)) for v in seconds.values()] == [(34, 57), (72, 83), (32, 34), (57, 71)]
