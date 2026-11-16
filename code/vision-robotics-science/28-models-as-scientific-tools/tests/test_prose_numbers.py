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
    ("the first of the ten turns up after 76 hours at the median", "s02_random",
     "median 76 (quartiles 30 to 120), mean 88.1, worst 362"),
    ("finds one after 15", "s03_loop", "median 15 (quartiles 11 to 20), mean 18.5, worst 81"),
    ("gets 99\\,\\% of them right", "s08_reread", "lookup completes 99%"),
    ("only 938 are different", "s01_lab", "the first 1,000 drawn hold 938"),
    ("which takes 1\\,071 draws", "s01_lab", "1,071 molecules drawn for 1,000 different ones"),
    ("only 968 different descriptor rows", "s01_lab",
     "1,000 candidates, 968 distinct descriptor rows of 14 numbers"),
    ("a mean of 0.466 and a spread of 0.353", "s01_lab",
     "property: mean 0.466, spread 0.353, best 2.236"),
    ("the ten hits lie at or above 1.921", "s01_lab", "hits: 10 candidates at or above 1.921"),
    ("The 100 runs give a mean of 88.1 and a median of 76, with a quarter of the runs past 120 "
     "hours and the worst at 362", "s02_random", "median 76 (quartiles 30 to 120), mean 88.1, "
     "worst 362"),
    ("The loop's median is 15 hours, ten of them random, and its mean 18.5", "s03_loop",
     "median 15 (quartiles 11 to 20), mean 18.5"),
    ("Its worst run, 81 hours", "s03_loop", "worst 81"),
    ("The forest takes 23 hours at the median and 24.4 on average", "s04_forest",
     "forest: median 23 hours (quartiles 16 to 31), mean 24.4"),
    ("contains 1.62 repeated molecules on average", "s05_batch", "as drawn greedy 1.62 2.8 3.66 of 5"),
    ("the loop finds 3.66 of that library's 5 different hits", "s05_batch", "3.66 of 5"),
    ("the greedy batch has 0.8 close pairs out of 28 and no repeats, and it finds 7.74 of 10 hits, "
     "against 7.52 for the diverse rule", "s05_batch", "distinct greedy 0.00 0.8 7.74 of 10"),
    ("against 7.52 for the diverse rule", "s05_batch", "distinct diverse 0.00 0.0 7.52 of 10"),
    ("At noise 0.6 the loop reports a best of 2.76 on average", "s06_noise",
     "0.60 2.76 1.74 64% | 2.06 1.77 70%"),
    ("have a true value of 1.74, and only 64\\,\\% of them are hits", "s06_noise",
     "0.60 2.76 1.74 64%"),
    ("At noise 1.0 it reports 3.24 for candidates worth 1.38", "s06_noise",
     "1.00 3.24 1.38 44% | 1.92 1.55 48%"),
    ("70\\,\\% against 64\\,\\% at noise 0.6", "s06_noise", "64% | 2.06 1.77 70%"),
    ("2.06 reported for a truth of 1.77, and at noise 1.0, 1.92 for 1.55", "s06_noise",
     "1.92 1.55 48%"),
    ("a mean absolute error of 0.255 and 0.271, against 0.272", "s07_surrogate",
     "size and elements : error 0.271 (spread 0.353)"),
    ("a mean absolute error of 0.255", "s07_surrogate",
     "all 14 descriptors: error 0.255 (spread 0.353); hours to a hit, median 15, mean 18.5"),
    ("against 0.272 for predicting the mean", "s07_surrogate", "the mean of the 50: error 0.272"),
    ("find a hit in 15 and 37 hours at the median", "s07_surrogate",
     "hours to a hit, median 37, mean 31.8"),
    ("The lookup completes 99\\,\\% of the training sentences exactly and none of the held-out "
     "ones", "s08_reread", "val : base model 1.899 bits per character on the second half; "
     "lookup completes 0%"),
    ("at 1.856 bits per character on training sentences and 1.899 on held-out ones",
     "s08_reread", "train: base model 1.856 bits per character on the second half"),
    ("All 300 training sentences are found, and none of the held-out ones; 5 of the held-out",
     "s09_canary", "val : 0 of 300 sentences in the training text whole; their next 25 "
     "characters, 5"),
    ("All 300 training sentences are found", "s09_canary",
     "train: 300 of 300 sentences in the training text whole; their next 25 characters, 300"),
    ("``Prime number'' retrieves a paragraph about prime brokers", "s10_retrieval",
     "What is a prime number? -> quant/markets-2/27-getting-access-fx"),
    ("retrieves the chapter on the air around us", "s10_retrieval",
     "-> physics/grade-2/04-air-around-us"),
    ("Two answers come from the right chapters: plate motions, and why there is a spread",
     "s10_retrieval", "-> quant/microstructure/04-why-there-is-a-spread"),
    ("At a noise of 0.05 the best candidate, 2.236", "s01_lab",
     "true 2.236; measured 2.242, 2.229, 2.268"),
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


def test_figure_data_and_arithmetic():
    hours = {r["method"]: r for r in table("hours.csv")}
    assert float(hours["random"]["median"]) == 76.5 and float(hours["gp"]["median"]) == 15.0
    assert float(hours["gp"]["p75"]) < float(hours["random"]["p25"])
    best = {int(r["hour"]): r for r in table("best.csv")}
    assert [round(float(best[20][m]), 2) for m in ("gp", "forest", "random")] == [1.94, 1.66, 1.51]
    first = {m: min(h for h in best if float(best[h][m]) >= float(best[h]["top"]))
             for m in ("gp", "forest")}
    ahead = min(h for h in best if float(best[h]["forest"]) > float(best[h]["gp"]))
    assert (first["forest"], first["gp"], ahead) == (51, 81, 33)
    assert best[120]["random"] == "2.0151"
    red = table("rediscovery.csv")
    assert [(r["lookup"], r["base"]) for r in red] == [("99.3", "0.0"), ("0.0", "0.0")]
    for text in ("to 1.94 at 20 hours against 1.66 for the forest and 1.51 at random",
                 "Random search reaches 2.02 at 120 hours",
                 "overtakes it at 33 hours and has found the best candidate in every run by 51, "
                 "which the Gaussian process does by 81", "scores 99.3\\,\\% on what it read"):
        assert text in TEX, text
    assert round(1001 / 11, 1) == 91.0 and "$(1\\,000 + 1)/(10 + 1) = 91.0$" in TEX
    assert round(0.05 / 0.353, 2) == 0.14 and round(1.0 / 0.353, 1) == 2.8
    assert (1.62 / 8 > 0.19) and "one experiment in five" in TEX
