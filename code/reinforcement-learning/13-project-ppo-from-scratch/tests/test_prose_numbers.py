"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("The critic's value at the start, 100.4, is now close to the 99.3 that the policy earns", "s05_scale",
     "critic at 100 start states: 100.4; discounted return the sampled policy earns there: 99.3"),
    ("a KL of 0.0025 against 0.0005 at the second row", "s05_scale", "51200 489.1 0.0025"),
    ("a KL of 0.0025 against 0.0005 at the second row", "s04_update", "51200 361.9 0.0005"),
    ("The entropy falls from 0.55 to 0.29", "s05_scale", "25600 268.1 0.0009 0.006 0.85 0.549"),
    ("The dip to 165.2 at 76\\,800 steps", "s05_scale", "76800 165.2"),
    ("one, which averages 499.9", "s06_acceptance_run", "499.9 500.0 500.0"),
    ("Both mutants pass the acceptance test, on all ten seeds", "s07_mutants",
     "time limit as a fall 500.0 500.0 500.0 10 True"),
    ("Three removals fail the test", "s09_ablation", "minibatches 5 478.2 425.0 3.7 False"),
    ("Three removals fail the test", "s09_ablation", "epochs 6 486.9 429.4 1.8 False"),
    ("the critic is 48\\% off", "s09_ablation", "reward scale 9 497.9 471.2 48.0 False"),
    ("GAE with $\\lambda = 1$, from 471.1 to 498.3, and no advantage normalisation, to 489.5", "s09_ablation",
     "GAE (lambda = 1) 10 500.0 498.3 1.1 True"),
    ("GAE with $\\lambda = 1$, from 471.1 to 498.3, and no advantage normalisation, to 489.5", "s09_ablation",
     "advantage norm. 10 500.0 489.5 2.1 True"),
    ("The return climbs from $-1\\,027$ to $-135$ in 64\\,000 steps", "s10_pendulum", "64000 -136.3"),
    ("its fall from 1.39 to 1.16", "s10_pendulum", "80000 -134.8 0.0002 0.000 0.96 1.163"),
]


def output(name):
    return " ".join((OUT / f"{name}.txt").read_text(encoding="utf8").split())


def table(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in output(step), evidence


def test_the_pendulum_ablation_paragraph():
    rows = {r["removed"]: r for r in table("pendulum.csv")}
    assert rows["nothing"]["median"] == "-149.5" and rows["reward scale"]["median"] == "-1050"
    assert rows["minibatches"]["median"] == "-1236" and rows["epochs"]["median"] == "-1255"
    assert (rows["clipping"]["median"], rows["clipping"]["lowest"], rows["clipping"]["highest"]) == ("-779.6", "-1137", "-226.9")
    assert rows["advantage norm."]["median"] == "-294.2" and rows["advantage norm."]["lowest"] == "-811"
    assert rows["orthogonal init"]["median"] == "-227.1" and rows["observation norm."]["median"] == "-169.9"
    for text in ("the median final return is $-149.5$", "without the reward scale, $-1\\,050$",
                 "$-1\\,236$ and $-1\\,255$", "a median of $-780$ and a spread from $-1\\,137$ to $-227$",
                 "the median falls to $-294$ and one seed to $-811$", "costs us only $-170$ against $-150$"):
        assert text in TEX, text


def test_the_ablation_figure_agrees_with_the_output():
    rows = table("ablation.csv")
    assert [r["removed"] for r in rows if r["passes"] == "0"] == ["reward scale", "minibatches", "epochs"]
    full = rows[0]
    clear = [r["removed"] for r in rows[1:] if float(r["high"]) < float(full["low"])]
    assert clear == ["minibatches", "epochs"]
    assert "only one minibatch and one epoch fall clear of the full agent" in TEX


def test_the_dashboard_caption():
    rows = table("dashboard.csv")
    assert all(abs(float(r["unscaled_ev"])) < 0.25 for r in rows)
    assert all(float(r["unscaled_kl"]) * 3 < float(r["ppo_kl"]) for r in rows[:3])
    assert all(0.47 < float(r["timelimit_entropy"]) < 0.50 for r in rows[3:])
    assert float(rows[-1]["ppo_ev"]) < 0 and float(rows[-1]["ppo_entropy"]) < 0.27
    assert "only the entropy stops falling, near 0.49" in TEX


def test_the_acceptance_caption():
    rows = table("acceptance.csv")
    early = [r for r in rows if float(r["steps"]) <= 102400]
    late = [r for r in rows if float(r["steps"]) >= 128000]
    assert all(min(float(r[f"seed{s}"]) for s in range(10)) < 220 for r in early)
    assert min(float(r[f"seed{s}"]) for r in late for s in range(10)) >= 492
    assert "from 128\\,000 steps on, none falls below 492" in TEX
