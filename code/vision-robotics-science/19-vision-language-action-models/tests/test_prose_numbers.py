"""Each number the chapter quotes appears in the step output or the figure data it came from."""
import csv
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
STRIP = r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}"
TEX = " ".join(re.sub(STRIP, r"\1", (ROOT / f"parts/vision-robotics-science/{HERE.name}.tex").read_text(encoding="utf8")).split())
OUT = HERE / "outputs"
FIG = ROOT / "figdata/vision-robotics-science" / HERE.name
HELD = ("red left : 65% failures: still 3, short 2, wrong way 2, other block 0 green right: 80% failures: still 1, short 2, wrong way 1, "
        "other block 0 blue up : 45% failures: still 2, short 8, wrong way 1, other block 0 yellow down : 65% failures: still 4, short 1, "
        "wrong way 2, other block 0 held out overall: 64%")
BINS = ("8 bins: worst error 3.75 cm/s, replayed 29%, final loss 0.105, model 69% 64 bins: worst error 0.47 cm/s, replayed 100%, "
        "final loss 0.401, model 62% 256 bins: worst error 0.12 cm/s, replayed 100%, final loss 0.705, model 37%")
ARMS = ("arm2, its own model : seen 62%, held out 64% arm2, the shared model: seen 55%, held out 62% "
        "arm3, its own model : seen 47%, held out 61% arm3, the shared model: seen 47%, held out 51%")
CLAIMS = [
    ("it carries out 62\\,\\% of the instructions it was trained on in new scenes, and 64\\,\\% of the four pairs it never saw", "s05_pretrain",
     "seen pairs: 62% of 240 new scenes succeed"),
    ("and 64\\,\\% of the four pairs it never saw", "s06_held_out", "held out overall: 64%"),
    ("the hand is down, pushing, in a fifth, and still in 60\\,\\%", "s01_demos", "hand down in 20% of the decisions, still in 60%"),
    ("Of the 100\\,000 decisions kept", "s01_demos", "10,000 of 10,000 demonstrations succeed and are kept 100,000 decisions"),
    ("a vocabulary of 11 words", "s01_demos", "instructions use 11 words"),
    ("The binned velocities are at most 0.469\\,cm/s off, and every replayed demonstration still succeeds", "s02_tokens",
     "worst 0.469 cm/s the first 200 demonstrations replayed through the bins: 100.0% succeed"),
    ("$-0.979$ falls in the first bin, 0, and $-0.204$ in bin 25", "s02_tokens", "-> tokens [ 0 25 0]"),
    ("The sequence is 25 tokens of width 96; the model has 384\\,737 parameters", "s03_sequence",
     "sequence of 25 tokens of width 96: 16 patches, 5 words, 1 state, 3 queries the queries' outputs: (1, 3, 96); logits per axis: 64 384,737 parameters"),
    ("From random weights the loss ends at 0.714, and no block moves in any of the 240 scenes", "s04_scratch",
     "final loss 0.714 seen pairs: 0% of 240 new scenes succeed blocks moved: 0 of 240 scenes"),
    ("The first stage puts its answers 1.7\\,cm from the named block on average", "s05_pretrain", "its answers are 1.7 cm from the block on average"),
    ("the model succeeds in 62\\,\\% of 240 new scenes, where the demonstrator succeeds in all", "s05_pretrain",
     "seen pairs: 62% of 240 new scenes succeed the scripted demonstrator on the same scenes: 100%"),
    ("from 45\\,\\% for blue up to 80\\,\\% for green right. Of its 29 failures, 10 moved no block, 13 moved the named block the named way, too little or with a neighbour, and 6 moved the named block another way; in none did another block move most",
     "s06_held_out", HELD),
    ("Without the words the model moves no block in any of the 240 scenes", "s07_no_words",
     "no instruction: 0% of the seen-pair scenes succeed the block that moved most is the instructed one in 0% of them no block moved 2 cm in 100% of them"),
    ("only 29\\,\\% of the demonstrations survive them. The trained models say the opposite: 8 bins do as well as 64, 69\\,\\% against 62\\,\\%", "s08_bins", BINS),
    ("and 256 bins do worst, 37\\,\\%", "s08_bins", BINS),
    ("The final losses, 0.105, 0.401 and 0.705", "s08_bins", BINS),
    ("On this task the tokens win: 62 and 64\\,\\% against 36\\,\\% on both, for a model of 1.19 million parameters against 0.38", "s09_diffusion",
     "tokens : 384,737 parameters, 7 min; seen 62%, held out 64% diffusion: 1,194,660 parameters, 9 min; seen 36%, held out 36%"),
    ("It takes about 7 minutes on one core", "s09_diffusion", "tokens : 384,737 parameters, 7 min"),
    ("On the two-link arm it loses 7 points on the seen pairs, 55 against 62\\,\\%, and 2 on the held-out ones; on the three-link arm it ties on the seen pairs, 47\\,\\%, and loses 10 points on the held-out ones, 51 against 61\\,\\%",
     "s10_two_arms", ARMS),
    ("47\\,\\% on the seen pairs against 62\\,\\%", "s10_two_arms", ARMS),
    ("on such starts the nearest block moved most in 62\\,\\% of the scenes. On starts anywhere it moved most in 24\\,\\%", "s11_near",
     "starts near the block: 38% succeed; the block nearest the start moved most in 62% starts anywhere : 35% succeed; the block nearest the start moved most in 24%"),
    ("38\\,\\% on the very starts they came from and 35\\,\\% on starts anywhere", "s11_near", "starts near the block: 38% succeed"),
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
    bins = [(int(r["bins"]), float(r["replayed"]), float(r["success"])) for r in table("bins.csv")]
    assert bins == [(8, 0.29, 0.69), (64, 1.0, 0.62), (256, 1.0, 0.37)]
    arms = {r["arm"]: [float(r[k]) for k in ("own_seen", "own_held", "shared_seen", "shared_held")] for r in table("arms.csv")}
    assert arms == {"arm2": [0.62, 0.64, 0.55, 0.62], "arm3": [0.47, 0.61, 0.47, 0.51]}
    pairs = {(r["colour"], r["direction"]): float(r["success"]) for r in table("pairs.csv")}
    assert len(pairs) == 16
    assert [pairs[p] for p in (("red", "left"), ("green", "right"), ("blue", "up"), ("yellow", "down"))] == [0.65, 0.8, 0.45, 0.65]
    seen = [v for (c, d), v in pairs.items() if (c, d) not in (("red", "left"), ("green", "right"), ("blue", "up"), ("yellow", "down"))]
    assert round(sum(seen) / len(seen), 3) == 0.625
    for text in ("The seen pairs range from 0.30, yellow left, to 0.80; the held-out ones, from 0.45 to 0.80",
                 "Open loop, 8 bins lose most of the demonstrations; closed loop, the model with 8 bins does best"):
        assert text in TEX, text
    assert min(seen) == 0.3 and pairs[("yellow", "left")] == 0.3 and max(seen) == 0.8
