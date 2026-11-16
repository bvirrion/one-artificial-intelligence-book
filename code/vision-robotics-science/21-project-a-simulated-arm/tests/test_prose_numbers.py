"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex")
                      .read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
CLAIMS = [
    ("Fifteen starts put the hand above the block, and 54 need a push to the left", "s01_acceptance",
     "pushes to the left: 54"),
    ("90 successes are compatible with anything from 83 to 94\\,\\%", "s01_acceptance",
     "90 of 100 would be reported as 83% to 94%"),
    ("cannot rule out a failure rate of 4\\,\\%", "s01_acceptance",
     "100 of 100 would be reported as 96% to 100%"),
    ("Every start succeeds, in a median of 2.4\\,s", "s02_controller",
     "time to the mark: median 2.4 s"),
    ("never more than 4\\,mm", "s02_controller", "largest 4.0 mm"),
    ("The blocks now stop 13\\,mm from the mark at the median, against 0.9\\,mm", "s03_integral",
     "with integral, block 30 % heavier: 100 of 100 succeed, final distance median 13.1 mm"),
    ("The 300 demonstrations give 10\\,828 decisions", "s04_policy",
     "300 episodes, 10,828 decisions"),
    ("The policy has 805\\,776 parameters and trains for 12\\,000 steps of 64 rows in 11 minutes",
     "s04_policy", "policy: 805,776 parameters, 10,828 rows, loss 0.096, 11 min on one core"),
    ("the policy on 45, with an interval from 36\\,\\% to 55\\,\\%", "s05_compare",
     "policy 45 of 100, interval 36% to 55%"),
    ("2.9\\,s at the median against 2.4", "s05_compare", "median 2.9 s"),
    ("from 45 to 65 points", "s05_compare", "paired interval +45% to +65%"),
    ("every one of the 55 starts that differ goes the same way", "s05_compare",
     "both succeed 45, the controller only 55, the policy only 0, neither 0"),
    ("scores from 45 to 55 on five sets of 100 starts", "s06_starts",
     "from 45 to 55 of 100, a spread of 10 points"),
    ("The policy scores between 41 and 45 under every change", "s07_perturb",
     "sensor noise 100 ( 96% to 100%) 41 ( 32% to 51%)"),
    ("from 45 nominal to 4 after one round and 0 after two, and on the heavier block from 43 to 1",
     "s08_dagger", "2 rounds, 24,946 rows: nominal 0, heavier block 1"),
    ("loses little to a camera moved 2\\,cm, 45 to 43, and 10 starts in all at 4\\,cm",
     "s09_randomise", "camera fixed : moved 0 cm 45 moved 2 cm 43 moved 4 cm 35"),
    ("succeeds on 3 starts in 100, wherever the camera is", "s09_randomise",
     "camera randomised, 3 cm: moved 0 cm 3 moved 2 cm 3 moved 4 cm 3"),
    ("45 down to 13", "s10_breaks", "a wider block : controller 100, policy 13 of 100"),
    ("the controller fails every start", "s10_breaks",
     "block read 3 cm off: controller 0, policy 45 of 100"),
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
    rows = {r["change"]: r for r in table("success.csv")}
    assert [float(rows[k]["controller"]) for k in rows] == [1.0] * 5
    assert [round(100 * float(rows[k]["policy"])) for k in rows] == [45, 43, 45, 41, 43]
    nominal, heavier = table("starts_nominal.csv"), table("starts_heavier.csv")
    assert sum(int(r["success"]) for r in nominal) == 45
    assert sum(int(r["success"]) for r in heavier) == 43
    assert round(1.3 * 1.47, 2) == 1.91 and round(1.5 * 1.47, 2) == 2.21
    assert round(1.3 / 64 * 100, 2) == 2.03                       # cm a pixel
