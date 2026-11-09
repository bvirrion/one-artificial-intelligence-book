"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from collections import deque
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
TEX = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/{HERE.name}.tex").read_text(encoding="utf8")).split())
SOL = " ".join(re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", (ROOT / f"parts/reinforcement-learning/solutions/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/reinforcement-learning" / HERE.name
CLAIMS = [
    ("from 10\\,000 random steps", "s01_data", "10000 training transitions"),
    ("puts the rod 58 degrees from where the rod is", "s03_rollout", "k = 30: angle error median 1.0 degrees, worst 57.8"),
    ("the worst is 178 degrees off", "s03_rollout", "k = 100: angle error median 4.1 degrees, worst 178.5"),
    ("It expects $-33$ on average over the next fifteen steps and gets $-47$; it over-expects by more than 20 on 27\\% "
     "of the steps, and the episodes return $-618$", "s09_exploit", "one model : mean return -618.3; 15-step plans "
     "imagined -33.0 on average, got -47.0; imagined above real by over 20 in 27% of steps"),
    ("about 0.01 on cos and sin and 0.02 on the speed, while the next observation is of size 0.6 to 3", "s01_data",
     "one-step error (cos, sin, speed): [0.0115 0.012 0.0219] ; size of the next obs: [0.81 0.587 3.212]"),
    ("Against the change in one step, 0.11 to 0.47", "s01_data", "size of the change: [0.1097 0.1165 0.4722]"),
    ("The speed runs from $-8$ to $8$", "s01_data", "speed from -8.0 to 8.0"),
    ("from 13\\% and 10\\% of the change to 1.6\\% and 1.8\\%. The speed improves least, from 4.8\\% to 4.2\\%",
     "s02_delta", "next obs, raw inputs : error (cos, sin, speed) [0.0142 0.0117 0.0225]; share of the change [0.13 "
     "0.101 0.048]"),
    ("from 13\\% and 10\\% of the change to 1.6\\% and 1.8\\%", "s02_delta", "share of the change [0.016 0.018 0.042]"),
    ("After 30 steps the median is 4.2 degrees for the first model and 1.0 for the second, and the worst 105 and 58",
     "s03_rollout", "k = 30: angle error median 4.2 degrees, worst 105.0"),
    ("to a squared length of 0.89 to 1.16", "s03_rollout", "k = 100: angle error median 9.5 degrees, worst 133.2; "
     "cos^2 + sin^2 from 0.89 to 1.16"),
    ("a median of 0.1 degrees after one step", "s03_rollout", "k = 1: angle error median 0.1 degrees, worst 0.2"),
    ("the true dynamics give a mean return of $-170.9$ over five starts and the learnt model $-167.5$", "s04_shooting",
     "true dynamics: returns -0.6 -128.7 -125.3 -116.5 -483.3; mean -170.9"),
    ("the true dynamics give a mean return of $-170.9$ over five starts and the learnt model $-167.5$", "s04_shooting",
     "learnt model : returns -0.6 -126.0 -125.0 -240.6 -345.5; mean -167.5"),
    ("Replanning at every step returns $-170.8$, every five steps $-195.4$", "s05_replan",
     "plan 15 steps ahead, replan every 5: mean return -195.4"),
    ("$-1066.6$ for plans of 15 steps, $-921.1$ for 50 and $-963.2$ for one plan of the whole episode", "s05_replan",
     "plan 15 steps ahead, replan every 15: mean return -1066.6"),
    ("$-1066.6$ for plans of 15 steps, $-921.1$ for 50 and $-963.2$ for one plan of the whole episode", "s05_replan",
     "plan 200 steps ahead, replan every 200: mean return -963.2"),
    ("The cross-entropy method, with 5 rounds of 100, returns $-143.8$", "s06_cem",
     "CEM, 5 rounds of 100 sequences: returns -0.3 -129.2 -125.1 -115.6 -348.8; mean -143.8"),
    ("Random shooting returns $-194$ on average whether it draws 100, 500 or 2\\,000", "s06_cem",
     "random shooting, 2000 sequences: returns -0.5 -128.9 -125.7 -242.3 -475.9; mean -194.6"),
    ("return between $-6$ and $-383$", "s07_loop", "iteration 3: 800 real steps; the episode just played returned -383.2"),
    ("gives $-144.4$ on the five fixed starts", "s07_loop", "the last model, five fixed starts: -0.3 -131.2 -126.5 "
     "-116.5 -347.5 ; mean -144.4"),
    ("Eight iterations, 1\\,800 real steps", "s07_loop", "iteration 8: 1800 real steps"),
    ("correlates with the ensemble's true error at 0.27, and by rank at 0.43", "s08_ensemble",
     "correlation of disagreement and true error: 0.27; of their ranks: 0.43"),
    ("the true error rises from 0.0019 to 0.0080, and the speed from 2.0 to 3.8", "s08_ensemble",
     "fifth 5 by disagreement: disagreement 0.0066, true error 0.0080, speed 3.8"),
    ("$-73.3$ against $-77.0$ and 0\\% of steps, and returns less: $-1017.6$ against $-618.3$", "s09_exploit",
     "worst member: mean return -1017.6; 15-step plans imagined -73.3 on average, got -77.0; imagined above real by "
     "over 20 in 0% of steps"),
    ("By the second, $n = 50$ needs 40 steps and Q-learning alone 532", "s10_dyna",
     "n = 0: median steps in episodes 1, 2, 3, 5, 10, 30: 724 532 365 238 96 18; real steps over 30 episodes, median "
     "4760"),
    ("1\\,343 with $n = 5$ and 1\\,102 with $n = 50$", "s10_dyna",
     "n = 50: median steps in episodes 1, 2, 3, 5, 10, 30: 622 40 17 16 16 16; real steps over 30 episodes, median 1102"),
    ("1\\,343 with $n = 5$", "s10_dyna", "real steps over 30 episodes, median 1343"),
]


@pytest.mark.parametrize(("claim", "step", "evidence"), CLAIMS)
def test_claim_in_output(claim, step, evidence):
    assert claim in TEX, claim
    assert evidence in " ".join((OUT / f"{step}.txt").read_text(encoding="utf8").split()), evidence


def rows(name):
    with open(FIG / name, encoding="utf8") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def test_rollout_figure_numbers():
    r = rows("rollout.csv")
    ratio = [x["raw_median"] / x["delta_median"] for x in r]
    assert round(min(ratio)) == 2 and round(max(ratio)) == 8 and "by a factor of 2 to 8" in TEX
    assert next(x["k"] for x in r if x["delta_p90"] > 30) == 42 and "passes 30 degrees at 42 steps" in TEX
    assert round(r[29]["delta_p90"], 1) == 8.5 and round(r[99]["delta_p90"]) == 76
    assert round(r[14]["delta_median"], 1) == 0.4 and round(r[14]["delta_p90"], 1) == 2.5
    assert "median error at 15 steps is 0.4 degrees and the 90th percentile 2.5" in SOL


def test_loop_figure_numbers():
    mb, sac = rows("loop_mb.csv"), rows("loop_sac.csv")
    first = [x["return"] for x in mb if x["steps"] == 600]
    last = [x["return"] for x in mb if x["steps"] == 2200]
    assert round(min(first + last)) == -226 and round(max(first + last)) == -184
    assert sorted(round(x["return"]) for x in mb if x["steps"] == 1000)[:2] == [-316, -261]
    assert max(x["return"] for x in mb) < -171 < -170 and len(mb) == 15
    assert [round(x["return"]) for x in sac[:3]] == [-1630, -248, -171]
    assert "$-171$ after 6\\,000, better than any of the loop's fifteen evaluations" in TEX


def test_imagined_figure_numbers():
    for name, share, top in (("imagined_one.csv", 0.29, 82), ("imagined_worst.csv", 0.0, 19)):
        gap = np.array([x["imagined"] - x["real"] for x in rows(name)])
        assert round((gap > 20).mean(), 2) == share and round(gap.max()) == top


def test_maze_shortest_path_is_14():
    walls = {(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)}
    seen, todo = {(2, 0): 0}, deque([(2, 0)])
    while todo:
        r, c = todo.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (r + dr, c + dc)
            if 0 <= n[0] < 6 and 0 <= n[1] < 9 and n not in walls and n not in seen:
                seen[n] = seen[(r, c)] + 1
                todo.append(n)
    assert seen[(0, 8)] == 14 and "a shortest path of 14 steps" in TEX


def test_hand_numbers_in_the_text():
    assert round(np.degrees(np.arcsin(6 / 15))) == 24  # the largest torque, 3 x 2, against gravity's 15 sin(theta)
    assert round(4000 / 600, 1) == 6.7 and round(4760 / 1102, 1) == 4.3
    assert round(1066.6 - 170.8) == 896 and round(195.4 - 170.8) == 25
    assert round(0.0080 / 0.0019, 1) == 4.2
