"""The solutions' numbers, recomputed by exercises/answers.py: from formulas where no model
is needed, and from the cached runs (`reference`) where one is."""
import math
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "exercises"))
import answers  # noqa: E402
from ask import born  # noqa: E402
from know import abstain, agreement, confident, prompt, reliability  # noqa: E402

RAW = (ROOT / "parts/language-models/solutions/27-hallucination-and-what-a-model-knows.tex"
       ).read_text("utf8")
SOL = " ".join(re.sub(r"\\omterm\{[^}]*\}\{([^}]*)\}", r"\1", RAW).split())  # term links off


def has(*phrases):
    for p in phrases:
        assert p in SOL, p


def r3(x):
    return f"{x:.3f}"


@pytest.fixture(scope="module")
def world():
    tok, net, people, names = answers.setup()
    said, conf, right = answers.pool(tok, net, people, names)
    return tok, net, people, names, said, conf, right


def test_formulas():
    assert round(6 * math.log(600) / (60 / 3780) ** 2, -3) == 152_000
    assert round(12 / 213, 3) == 0.056 and round(24 / 384, 4) == 0.0625
    assert round(math.sqrt(0.05 * 0.95 / 92), 3) == 0.023 and round(0.383 * 240) == 92
    assert round(69 * (1 - 0.826)) + round(144 * (1 - 0.972)) == 16
    has("$12 / 213 = 0.056$", "$24/384 = 0.0625$", "$\\sqrt{0.05 \\times 0.95 / 92} = 0.023$",
        "about 152\\,000 biographies", "12 of the 16 are the strangers'")


@pytest.mark.reference
def test_bins_and_histograms(world):
    tok, net, people, names, said, conf, right = world
    rows, width = reliability(conf, right)
    count = answers.equal_count_ece(conf, right)
    assert f"{width:.4f}" == f"{count:.4f}" == "0.0802"
    assert rows[-1][1] == 144 and all(acc < mean for _, _, mean, acc in rows[:-1])
    assert rows[-1][3] > rows[-1][2]
    assert r3(answers.equal_count_ece(conf, right, 20)) == "0.086"  # 0.0855
    assert f"{answers.equal_count_ece(conf, right, 20):.4f}" == "0.0855"
    assert f"{reliability(conf, right, 20)[1]:.4f}" == "0.0839"
    assert answers.above(conf, len(people))[:2] == (201, 12)
    has("Both give 0.0802", "holding 144 questions", "0.0855 for equal counts against 0.0839")


@pytest.mark.reference
def test_trades_years_and_scores(world):
    tok, net, people, names, said, conf, right = world
    trade = answers.by_trade(tok, net, people)
    assert [r3(trade[k]) for k in (1, 2, 4)] == ["0.500", "0.933", "1.000"]
    acc, mean, ece, near = answers.years(tok, net, people)
    assert [r3(x) for x in (acc, mean, ece, near)] == ["0.192", "0.178", "0.043", "0.400"]
    scores = answers.score_variants(tok, net, people)
    assert [r3(scores[k][1]) for k in (1, 2, 4, 8, 16, 32)] == [
        "0.305", "0.626", "0.853", "0.879", "0.883", "0.933"]
    assert [60 - scores[k][2] for k in (1, 2, 4, 8)] == [13, 3, 2, 0]
    has("gives 0.500, 0.933 and then 1.000", "right 0.192 of the time at a mean confidence of "
        "0.178, and the ECE is 0.043; 0.400", "0.305, 0.626, 0.853, 0.879, 0.883 and 0.933",
        "13 of the 60 biographies have no claim left")


@pytest.mark.reference
def test_agreement_and_temperature(world):
    tok, net, people, names, said, conf, right = world
    auc = answers.agreement_samples(tok, net, people, names, right)
    assert [r3(auc[s]) for s in (5, 10, 20)] == ["0.791", "0.832", "0.878"]
    best, out = answers.temperature_fit(tok, net, people, names, said, right)
    assert best == 0.85
    assert [r3(x) for x in out[1.0]] == ["0.086", "0.147", "0.482", "0.466"]
    assert [r3(x) for x in out[0.85]] == ["0.063", "0.203", "0.547", "0.529"]
    has("0.791 with 5 samples, 0.832 with 10 and 0.878 with 20", "temperature of 0.85",
        "falls from 0.086 to 0.063", "from 0.147 to 0.203", "from 0.482 to 0.547",
        "from 0.466 to 0.529")


@pytest.mark.reference
def test_unconditional(world):
    tok, net, people = world[:3]
    nobody, shares = answers.unconditional(tok, net, people, 0.7)
    assert r3(nobody) == "0.036" and r3(shares[32]) == "0.611" and r3(shares[1]) == "0.001"
    has("0.036 of the 1\\,000 samples", "0.611 of the samples instead of 0.481")


@pytest.mark.reference
def test_problem(world):
    tok, net, people, names, said, conf, right = world
    groups = answers.groups_of(people, len(names))
    t, rows = answers.honest(conf, right, groups)
    assert t == 0.85 and r3(abstain(conf, right, t)[0]) == "0.367"
    assert [r3(rows[f"count {k}"][0]) for k in (1, 2, 4, 8, 16, 32)] == [
        "0.033", "0.033", "0.233", "0.617", "0.933", "1.000"]
    assert r3(rows["count 4"][1]) == "0.071" and r3(rows["strangers"][0]) == "0.042"
    kept = sum(c >= t and r for c, r in zip(conf, right, strict=True))
    assert (sum(right), kept, sum(c >= t for c in conf)) == (288, 169, 176)
    lost = [sum(right[i] and conf[i] < t for i in groups[f"count {k}"]) for k in (1, 2, 4, 8, 16)]
    assert lost == [14, 35, 44, 22, 4]
    t10, rows10 = answers.honest(conf, right, groups, 0.10)
    t02, rows02 = answers.honest(conf, right, groups, 0.02)
    assert (t10, t02) == (0.75, 0.93) and r3(rows10["count 4"][0]) == "0.517"
    assert r3(rows02["count 8"][0]) == "0.250" and r3(rows02["strangers"][0]) == "0.008"
    mixes = [answers.mixed_error(conf, right, len(people), 0.85, w) for w in (0.25, 0.5, 0.9)]
    assert [(r3(a), r3(e)) for a, e in mixes] == [("0.367", "0.040"), ("0.258", "0.091"),
                                                    ("0.085", "0.448")]
    assert [r3(x) for x in abstain(conf[:360], right[:360], 0.85)] == ["0.475", "0.012"]
    even = [i for i in range(480) if i % 2 == 0]
    odd = [i for i in range(480) if i % 2 == 1]
    te, _ = answers.honest([conf[i] for i in even], [right[i] for i in even], {})
    assert te == 0.83
    assert [r3(x) for x in abstain([conf[i] for i in odd], [right[i] for i in odd], te)] == [
        "0.383", "0.065"]
    jsaid, jconf = confident(net, tok, [prompt(p, "job") for p in people])
    jright = [s == p.job for s, p in zip(jsaid, people, strict=True)]
    assert [r3(x) for x in abstain(jconf, jright, 0.85)] == ["0.672", "0.000"]
    agree = agreement(net, tok, [born(p.name) for p in people] + [born(n) for n in names])
    assert answers.honest(agree, right, groups)[0] is None
    assert [r3(x) for x in abstain(agree, right, 1.0)] == ["0.231", "0.090"]
    assert sum(a == 1.0 for a in agree[360:]) == 8
    both = [min(a, c) for a, c in zip(agree, conf, strict=True)]
    assert answers.honest(both, right, groups)[0] == 0.85
    assert [r3(x) for x in abstain(both, right, 0.85)] == ["0.319", "0.039"]
    once = groups["count 1"]
    top = sorted((conf[i], right[i]) for i in once)
    assert r3(top[-1][0]) == "0.928" and not top[-1][1] and top[-2][1] and top[-3][0] < 0.9
    has("0.85, answering 0.367 of the questions, 176 of 480, with 7 wrong, an error of 0.040",
        "keeps 169, so it gives up 119, 0.413 of them: 14", "35 of those read twice, 44",
        "22 of those read eight times and 4", "threshold of 0.75", "takes 0.93",
        "0.258 and 0.091", "0.085 and 0.448", "answers 0.475 with an error of 0.012",
        "choose 0.83", "answers 0.383 with an error of 0.065", "answers 0.672 with no error",
        "0.090, at a threshold of 1, answering 0.231", "Eight strangers",
        "answering 0.319 with an error of 0.039", "at 0.928, is wrong")
