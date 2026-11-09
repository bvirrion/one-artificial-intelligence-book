"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import math
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("solved after 2\\,210 to 4\\,006 steps of experience; 4 goals of the 48 are solved", "s01_tasks",
     "goal 42, a corner, 6 moves away: solved after 4,006 steps"),
    ("solved after 2\\,210 to 4\\,006 steps", "s01_tasks", "goal 6, a corner, 6 moves away: solved after 2,210 steps"),
    ("4 goals of the 48 are solved", "s01_tasks", "goals solved of the 48 in the room: 4"),
    ("The corners are solved after 558 to 836 steps", "s02_every_goal", "goal 48, a corner: solved after 558 steps"),
    ("all 48 goals by 836 steps, 44 of them never once commanded", "s02_every_goal",
     "goals solved of the 48 in the room: 48, the last after 836 steps; 44 of them never commanded"),
    ("At 5 bits the agent reaches every goal. At 8 bits it reaches 3\\%, and its replay held 54 rewarded transitions",
     "s03_bitflip", "8 bits, plain DQN, 2,000 episodes: success 0.03; rewarded transitions in the replay 54"),
    ("At 5 bits the agent reaches every goal", "s03_bitflip", "5 bits, plain DQN, 2,000 episodes: success 1.00"),
    ("random flips reach the goal in 2.72\\% of episodes, by simulation and exactly: 54.4 rewards", "s04_rare",
     "8 bits, random flips: 0.0272 of 199,226 episodes reach the goal; exact 0.0272"),
    ("54.4 rewards expected in 2\\,000 episodes", "s04_rare", "expected rewards in 2,000 random episodes 54.4"),
    ("0.85 rewards expected in 2\\,000 episodes at 15 bits, 0.036 at 20", "s04_rare",
     "15 bits: chance 4.25e-04, 13.93 x 2^-n; expected rewards in 2,000 random episodes 0.85"),
    ("0.036 at 20", "s04_rare", "expected rewards in 2,000 random episodes 0.0361"),
    ("reaches 99\\% of new goals and its replay holds 4\\,899 rewarded transitions. With the old reward kept, 0\\% and 2",
     "s05_hindsight", "15 bits, hindsight, final state: success 0.99; rewarded transitions in the replay 4,899"),
    ("With the old reward kept, 0\\% and 2", "s05_hindsight",
     "15 bits, hindsight, old reward: success 0.00; rewarded transitions in the replay 2"),
    ("a random-hit chance of $1.8 \\times 10^{-5}$", "s04_rare", "20 bits: chance 1.81e-05"),
    ("the future strategy reaches 72\\% of new goals in 2\\,000 episodes, from 43\\,945 rewarded transitions",
     "s06_future", "20 bits, hindsight, future k = 4: success 0.72; rewarded transitions 43,945"),
    ("104 cells and 4 hallways; each option's policy covers its room, of 20 to 30 cells", "s07_rooms",
     "104 cells, 4 hallways; 8 hallway options, policies over [25, 25, 30, 30, 25, 25, 20, 20] cells"),
    ("the options cut the steps per episode from 633.2 to 138.2", "s08_smdp",
     "primitives and hallway options , 10 seeds: steps per episode, episodes 1-10 138.2, 11-50 61.7, 251-300 41.3"),
    ("from 633.2 to 138.2", "s08_smdp", "primitives only , 10 seeds: steps per episode, episodes 1-10 633.2, 11-50 107.3, "
     "251-300 45.5"),
    ("45.5 against 41.3 steps over episodes 251 to 300", "s08_smdp", "251-300 45.5"),
    ("With $\\gamma^k$ the value believed at the start, 0.040, is what the greedy policy earns", "s09_discount",
     "discount gamma^k across an option: value believed at the start 0.040, earned 0.040"),
    ("With $\\gamma$ the start is believed worth 0.404 and earns 0.037", "s09_discount",
     "discount gamma across an option: value believed at the start 0.404, earned 0.037; steps per episode, 251-300 44.3"),
    ("44.3 steps per late episode against 41.3", "s09_discount", "251-300 41.3"),
    ("One step on 10 points brings MAML to 1.245, and ten to 1.041", "s10_maml",
     "MAML , 3,000 iterations: error before adapting 3.011; after 1 step on 10 points 1.245; after 10 steps 1.041"),
    ("to 27.7 and then not-a-number; its best step size here, 0.001, reaches only 2.562", "s10_maml",
     "pretrained, 3,000 iterations: error before adapting 2.951; after 1 step on 10 points 27.668; after 10 steps nan"),
    ("its best step size here, 0.001, reaches only 2.562", "s10_maml",
     "pretrained, one step with other sizes: 0.001 2.562, 0.003 3.895, 0.03 277.330"),
    ("about equally bad, 3.011 and 2.951", "s10_maml", "error before adapting 2.951"),
    ("Without second derivatives: 3.045 before, 1.821 after one step, 1.145 after ten", "s11_first_order",
     "first-order MAML, 3,000 iterations: error before adapting 3.045; after 1 step on 10 points 1.821; after 10 steps "
     "1.145"),
    ("worse after one step, 1.821 against 1.245, and close after ten, 1.145 against 1.041", "s10_maml",
     "after 1 step on 10 points 1.245; after 10 steps 1.041"),
]


@pytest.mark.parametrize(("prose", "step", "output"), CLAIMS)
def test_claim(prose, step, output):
    assert prose in TEX, prose
    assert output in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), output


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return list(csv.DictReader(f))


def test_bits_figure_numbers():
    r = {(int(x["bits"]), x["method"]): [float(x[f"seed{i}"]) for i in range(3)] for x in rows("bits.csv")}
    assert r[(8, "plain")] == [0.033, 0.041, 0.118] and "Plain DQN reaches 0.03 to 0.12 at 8 bits" in TEX
    assert max(max(r[(n, "plain")]) for n in (10, 15)) == 0.004 and "at most 0.004 beyond" in TEX
    assert all(r[(n, m)] == [1.0] * 3 for n in (5, 8, 10) for m in ("final", "future"))
    assert min(r[(20, "future")]) == 0.719 and max(r[(20, "future")]) == 0.759
    assert min(r[(20, "final")]) == 0.545 and max(r[(20, "final")]) == 0.614
    assert "0.719 to 0.759 against 0.545 to 0.614" in TEX
    assert min(r[(15, "final")] + r[(15, "future")]) > 0.98 and "both relabelling strategies solve 15 bits" in TEX
    assert r[(20, "future")][0] == 0.72  # the same run as s06
    for name in ("plain", "final", "future"):
        for x in rows(f"bits_{name}.csv"):
            seeds = r[(int(x["bits"]), name)]
            assert math.isclose(float(x["mean"]), sum(seeds) / 3, rel_tol=1e-3)


def test_rooms_figure_numbers():
    r = rows("rooms.csv")
    prim = [float(x["primitives"]) for x in r]
    opt = [float(x["options"]) for x in r]
    assert round(sum(prim[:10]) / 10, 1) == 633.2 and round(sum(opt[:10]) / 10, 1) == 138.2
    assert next(i for i, v in enumerate(opt) if v < 100) + 1 == 5 and next(i for i, v in enumerate(prim) if v < 100) + 1 == 22
    assert "below 100 steps by episode 5, with primitives only by episode 22" in TEX


def test_maml_figure_numbers():
    r = rows("maml.csv")
    err = {k: sum((float(x[k]) - float(x["truth"])) ** 2 for x in r) / len(r)
           for k in ("maml0", "maml1", "pretrained0", "pretrained1")}
    printed = {"maml0": 5.089, "maml1": 1.233, "pretrained0": 5.232, "pretrained1": 3.087}  # fig_maml.py, full precision
    assert all(abs(err[k] - v) < 0.002 for k, v in printed.items())  # the CSV keeps 4 digits
    assert "from 5.089 to 1.233; the pretrained net's goes from 5.232 to 3.087" in TEX
    assert len(rows("maml_points.csv")) == 10


def test_hand_numbers_in_the_text():
    assert round(1 / 4.25e-4, -2) == 2400 and "about once in 2\\,400 episodes" in TEX
    assert 2**30 == 1_073_741_824 and "1.07 billion patterns at 30 bits" in TEX
    assert 2**15 == 32768 and 7 * 7 - 1 == 48
    assert round(math.log(0.404) / math.log(0.9), 1) == 8.6 and round(math.log(0.037) / math.log(0.9), 1) == 31.3
    assert round(3294 / 776, 1) == 4.2 and round(2210 / 836, 1) == 2.6 and round(4006 / 650, 1) == 6.2
    assert "between two and a half and six times sooner" in TEX
