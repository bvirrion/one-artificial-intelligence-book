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
    ("we record its paths from 20 starting cells", "s01_grid", "20 demonstrations, 172 states"),
    ("the three demonstration steps that start in water", "s01_grid", "terrain of the states they visit: [120 49 3]"),
    ("Four rewards out of five explain every demonstration", "s02_trap", "reward water only [ 0. 0. -1.]: makes all 20 "
     "demonstrations optimal: True"),
    ("Only one of our five rewards, one that prefers grass to road, is ruled out", "s02_trap",
     "reward grass is best [-0.3 -0.1 -1. ]: makes all 20 demonstrations optimal: False"),
    ("The expert collects 5 road steps, 2.45 grass and 0.15 water per walk", "s03_counts", "expert [5. 2.45 0.15]"),
    ("grass costs 2.4 roads and water 8.4", "s04_maxent", "in road units [-1. -2.4 -8.38]; gap [-0.002 -0.006 -0.024]"),
    ("68\\% of the cells of its own map, 37\\% and 5\\% of the new ones", "s05_transfer",
     "cloned policy : reaches the goal from 37% of cells"),
    ("68\\% of the cells of its own map, 37\\% and 5\\% of the new ones", "s05_transfer",
     "cloned policy : reaches the goal from 5% of cells"),
    ("$\\hat r$ orders 99\\% of held-out pairs as the rater did", "s06_preferences", "ordered as the rater did: 99.0%"),
    ("with a correlation of 0.92", "s06_preferences", "correlation 0.916"),
    ("every seed ends between $-155$ and $-197$", "s07_loop", "-196.6 -196.7; labels 1000"),
    ("every seed ends between $-155$ and $-197$", "s07_loop", "-167.8 -155.0; labels 1000"),
    ("slip back, to $-429$ and $-349$", "s07_loop", "-153.7 -348.7; labels 200"),
    ("slip back, to $-429$ and $-349$", "s07_loop", "-428.8 -205.0; labels 200"),
    ("predicts 94 to 98\\% of the rater's new choices", "s08_fooled", "95% 95% 94% 98%"),
    ("the play's look rises from 2.2--2.4 in the first ten rollouts to about 3.5", "s08_fooled", "2.17 3.36 3.43 3.47 3.51"),
    ("ends between $-1\\,619$ and $-1\\,651$ on every seed", "s08_fooled", "-1652.0 -1651.5"),
    ("ends between $-1\\,619$ and $-1\\,651$ on every seed", "s08_fooled", "-1619.9 -1619.3"),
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


def test_the_ratios_of_the_random_walk():
    assert round(10.14 / 5, 1) == 2.0 and 4.5 < 11.68 / 2.45 < 5 and 35 < 5.61 / 0.15 < 40
    assert "twice the road, nearly five times the grass, and nearly forty times the water" in TEX


def test_the_failure_quotes_the_unnormalised_run():
    for text in ("$(-213.5, -255.8, -123.0)$", "$(-5.9, -10.5, -6.0)$", "$(-41, -52, -37)$",
                 "$-18\\,749$, $-18\\,746$ and $-14\\,757$"):
        assert text in TEX, text
    assert "gap [ -5.925 -10.464 -6.009]" in output("s04_maxent")


def test_the_loop_figure_and_its_paragraph():
    final = {r["seed"]: r for r in table("loop_final.csv")}
    assert [final[k]["true"] for k in "012"] == ["-134.8", "-198.9", "-155.3"]
    assert [final[k]["online"] for k in "012"] == ["-155", "-196.7", "-168"]
    assert "ends at $-134.8$, $-198.9$ and $-155.3$" in TEX and "ends at $-155.0$, $-196.7$ and $-168.0$" in TEX
    rows = table("loop_returns.csv")
    late = rows[3:]
    assert min(float(r["offline_lo"]) for r in late) == -428.8 and max(float(r["offline_hi"]) for r in late) > -155
    assert min(float(r["online_lo"]) for r in late) > -197 and max(float(r["online_hi"]) for r in late) == -155
    assert "the offline seeds lie between $-154$ and $-429$, the online ones between $-155$ and $-197$" in TEX
    first = min(float(r[f"{n}_lo"]) for r in rows[:1] for n in ("true", "online", "offline"))
    assert first > max(float(r["fooled_hi"]) for r in rows)
    accuracy = table("loop_accuracy.csv")
    for block in (accuracy[:10], accuracy[30:]):
        assert abs(sum(float(r["online"]) for r in block) / 10 - 0.95) < 0.006
    assert "already ordered about 95\\% of the rater's twenty new pairs" in TEX


def test_the_transfer_caption_matches_the_clone_paths():
    rows = table("paths_clone.csv")
    walks, walk = [], []
    for r in rows:
        if r["x"] == "nan":
            walks.append(walk)
            walk = []
        else:
            walk.append((int(float(r["x"])), int(float(r["y"]))))
    reached = [w[-1] == (7, 0) for w in walks]
    assert reached == [True, False, False, True] and walks[1][-1] == walks[1][-2] and walks[2][-1] == walks[2][-2]
    assert "reaches it only from the top left corner and the middle cell" in TEX
