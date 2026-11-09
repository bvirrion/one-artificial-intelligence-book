"""Every numerical answer in the solutions file, recomputed."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
NAME = "22-project-a-small-translator-with-attention"
SOL = " ".join((ROOT / f"parts/deep-learning/solutions/{NAME}.tex").read_text(encoding="utf8").split())
SOL = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", SOL)
TEX = " ".join((ROOT / f"parts/deep-learning/{NAME}.tex").read_text(encoding="utf8").split())
TEX = re.sub(r"\\omterm\{[^{}]*\}\{((?:[^{}]|\{[^{}]*\})*)\}", r"\1", TEX)


def run(script, *args):
    return subprocess.run([sys.executable, str(HERE / "exercises" / script), *args], capture_output=True, text=True,
                          check=True, cwd=HERE / "exercises").stdout


def out(step):
    return (HERE / "outputs" / f"{step}.txt").read_text(encoding="utf8")


def scores(text, label):
    """The three compositional (or random) scores a retrain or acceptance line prints, as floats."""
    return [float(x) for x in re.findall(label, text)]


def acceptance():
    text = out("s08_acceptance")
    rows = {}
    for model, split, values in re.findall(r"^(GRU|transformer)\s+(random|compositional)\s*: ([\d. ]+?)  mean", text,
                                           re.M):
        rows[model, split] = [float(v) for v in values.split()]
    return rows


def mean(xs):
    return sum(xs) / len(xs)


def test_exercise_1_count():
    text = run("count.py")
    for line in ("5 words:   2800 sentences, each drawn with probability 6.25e-05",
                 "6 words:  33600 sentences, each drawn with probability 1.04e-05",
                 "7 words: 100800 sentences, each drawn with probability 1.74e-06",
                 "one clause: 137200 sentences; two clauses: 1.882e+10",
                 "5 words: 125", "6 words: 66", "7 words: 6", "expected in all: 197"):
        assert line in text
    assert 20 * 7 * 20 == 2_800 and 2 * 20 * 7 * 120 == 33_600 and 120 * 7 * 120 == 100_800
    assert 0.7 * (1 / 40) ** 2 / 7 == pytest.approx(6.25e-5)
    assert "about 125 repeats of five words, 66 of six and 6 of seven, 197 in all, against the 205 measured" in SOL
    assert "(110, 83 and 12)" in SOL
    assert "5 words: 110 of 153" in out("s01_pairs") and "6 words:  83 of 382" in out("s01_pairs")
    assert "7 words:  12 of 170" in out("s01_pairs")


def test_exercise_2_translate():
    from lab.toylang import translate
    words, align = translate("some old foxes chase a bird because a king sees some queens".split())
    assert " ".join(words) == "ou hime ka o miru dene kitsu furu ka tori o orun"
    assert ", ".join(map(str, align)) in SOL and "is 8, 11, 10, 11, 9, 6, 2, 1, 0, 5, 5, 3" in SOL
    assert set(range(12)) - set(align) == {4, 7}  # the two articles a
    assert "\\texttt{ou hime ka o miru}" in SOL and "\\texttt{kitsu furu ka tori o orun}" in SOL


def test_problem_part_i():
    d = 0.205
    assert round(100 * (0.98 - d) / (1 - d), 1) == 97.5 and round(100 * (0.80 - d) / (1 - d), 1) == 74.8
    assert "$g = 0.775/0.795 = 97.5\\,\\%$" in SOL and "$g = 0.595/0.795 = 74.8\\,\\%$" in SOL
    assert "205 of 1000" in out("s01_pairs")


def test_problem_part_ii_gaps():
    rows = acceptance()
    gru = [100 * (r - c) for r, c in zip(rows["GRU", "random"], rows["GRU", "compositional"], strict=True)]
    tf = [100 * (r - c) for r, c in zip(rows["transformer", "random"], rows["transformer", "compositional"],
                                        strict=True)]
    assert [round(g, 1) for g in gru] == [30.6, 51.8, 47.3] and [round(g, 1) for g in tf] == [7.8, 4.7, 41.2]
    assert round(mean(gru), 1) == 43.2 and round(max(gru) - min(gru), 1) == 21.2
    assert round(mean(tf), 1) == 17.9 and round(max(tf) - min(tf), 1) == 36.5
    assert "GRU: 30.6, 51.8 and 47.3 points, mean 43.2, spread 21.2" in SOL
    assert "Transformer: 7.8, 4.7 and 41.2 points, mean 17.9, spread 36.5" in SOL
    assert min(gru) < max(tf) < max(gru)  # question 9: the worst transformer seed is inside the GRU's range
    assert "random 99.4\\,\\% (98.4 to 100); compositional 81.5\\,\\% (57.2 to 95.3)" in SOL
    assert "compositional 56.8\\,\\% (48.2 to 69.4)" in SOL


def test_problem_part_iii_rules():
    text = out("s10_rules")
    assert "GRU: 306 wrong sentences" in text and "held-out noun 264" in text and "hime -> kitsu (178)" in text
    assert "transformer: 81 wrong sentences" in text and "held-out noun 77" in text
    assert (round(100 * 264 / 306), round(100 * 77 / 81), round(100 * 178 / 306)) == (86, 95, 58)
    assert "264 of 306 for the GRU, 86\\,\\%, and in 77 of 81 for the transformer, 95\\,\\%" in SOL
    assert "178 of its 306 first mistakes, 58\\,\\%" in SOL
    assert "fox   in training: subject    0, object 3024" in out("s02_split") and "3\\,024 times" in SOL


@pytest.mark.reference
def test_exercise_3_by_clauses():
    text = run("by_clauses.py")
    for line in ("random        test, 1 clause  (662): GRU 1.000, transformer 1.000",
                 "random        test, 2 clauses (338): GRU 1.000, transformer 0.991",
                 "compositional test, 1 clause  (543): GRU 0.703, transformer 0.980",
                 "compositional test, 2 clauses (457): GRU 0.683, transformer 0.847"):
        assert line in text
    assert round(100 * (1 - 0.980)) == 2 and round(100 * (0.991 - 0.847)) == 14
    assert "the GRU scores 70.3\\,\\% on one clause and 68.3\\,\\% on two, the transformer 98.0 and 84.7\\,\\%" in SOL
    assert "its gap is 2 points on one-clause sentences and 14 on two-clause ones" in SOL
    assert "the gap is 2 points on one clause and 14 on two" in SOL


@pytest.mark.reference
def test_exercise_4_cat():
    text = run("retrain.py", "cat")
    rand, comp = scores(text, r"random (\d\.\d+)"), scores(text, r"compositional (\d\.\d+)")
    assert rand == [0.985, 0.978, 1.0] and comp == [0.736, 0.967, 0.805]
    gaps = [100 * (r - c) for r, c in zip(rand, comp, strict=True)]
    assert round(min(gaps)) == 1 and round(max(gaps)) == 25 and round(mean(gaps)) == 15
    assert round(100 * mean(comp), 1) == 83.6
    assert "73.6, 96.7 and 80.5\\,\\%" in SOL and "a mean of 83.6\\,\\%" in SOL and "from 1 to 25 points" in SOL


@pytest.mark.reference
def test_exercise_5_no_mask():
    text = run("no_mask.py")
    without, masked = text.split("the transformer of the acceptance test, with its mask:")
    for words, count in ((5, 38), (6, 379), (7, 245), (15, 24)):
        assert f"{words:2d} words ({count:3d}): padded 1.000, not padded 1.000" in without
        assert f"{words:2d} words ({count:3d}): padded 1.000, not padded 1.000" in masked
    assert "12 words ( 84): padded 1.000, not padded 0.988" in without
    assert "12 words ( 84): padded 0.988, not padded 0.988" in masked
    assert round(84 * (1 - 0.988)) == 1
    assert "only the twelve-word sentences move, from 100 to 98.8\\,\\% without pads, one sentence of 84" in SOL


@pytest.mark.reference
def test_exercise_6_hard_attention():
    text = run("hard_attention.py")
    assert "weights as trained        : random 1.000, compositional 0.694" in text
    assert "weights all on the largest: random 0.998, compositional 0.754" in text
    assert "weights uniform           : random 0.002, compositional 0.000" in text
    assert "99.8\\,\\% on the random test and 75.4\\,\\% on the compositional one" in SOL
    assert "A uniform average: 0.2 and 0\\,\\%" in SOL and round(75.4 - 69.4) == 6


@pytest.mark.reference
def test_exercise_7_few():
    rows = acceptance()
    for change, values, average in (("few10", [0.928, 0.959, 0.829], 90.5), ("few100", [0.997, 0.996, 0.958], 98.4)):
        text = run("retrain.py", change)
        assert scores(text, r"compositional (\d\.\d+)") == values and scores(text, r"random (\d\.\d+)") == [1.0] * 3
        assert round(100 * mean(values), 1) == average
    assert round(100 * mean(rows["GRU", "compositional"]), 1) == 56.8
    assert "92.8, 95.9 and 82.9\\,\\% on the compositional test, a mean of 90.5\\,\\%" in SOL
    assert "with 100, 99.7, 99.6 and 95.8\\,\\%" in SOL and "and a hundred to 98.4\\,\\%" in SOL
    assert round(100 * 10 / 20_000, 2) == 0.05


@pytest.mark.reference
def test_exercise_8_longer_and_wide():
    rows = acceptance()
    spreads = [100 * (max(rows["GRU", "compositional"]) - min(rows["GRU", "compositional"]))]
    randoms = []
    for change, values, average in (("longer", [0.863, 0.403, 0.482], 58.3), ("wide", [0.600, 0.392, 0.665], 55.2)):
        text = run("retrain.py", change)
        assert scores(text, r"compositional (\d\.\d+)") == values
        assert round(100 * mean(values), 1) == average
        spreads.append(100 * (max(values) - min(values)))
        randoms += scores(text, r"random (\d\.\d+)")
    assert round(min(spreads)) == 21 and round(max(spreads)) == 46 and min(randoms) >= 0.98
    assert abs(58.3 - 56.8) < min(spreads) and abs(55.2 - 56.8) < min(spreads)
    assert "86.3, 40.3 and 48.2\\,\\% on the compositional test, a mean of 58.3\\,\\%" in SOL
    assert "60.0, 39.2 and 66.5\\,\\%, a mean of 55.2\\,\\%" in SOL and "from 21 to 46 points" in SOL


@pytest.mark.reference
def test_problem_part_ii_audit():
    text = run("audit.py")
    assert "second call: 252 repeats, 748 new sentences" in text
    rows = [tuple(float(x) for x in m) for m in re.findall(
        r"second call (\d\.\d+) \(repeats (\d\.\d+), new (\d\.\d+)\)", text)]
    assert len(rows) == 9
    lead_150 = [100 * (r - n) for _, r, n in rows[:3]]
    whole_150 = [100 * (s - n) for s, _, n in rows[:3]]
    lead_300 = [100 * (r - n) for _, r, n in rows[3:6]]
    assert (round(min(lead_150), 1), round(max(lead_150), 1)) == (1.5, 11.4)
    assert (round(min(whole_150), 1), round(max(whole_150), 1)) == (0.4, 2.9)
    assert (round(min(lead_300), 1), round(max(lead_300), 1)) == (0.1, 8.3)
    assert all(row == (1.0, 1.0, 1.0) for row in rows[6:])
    assert rows[2] == (0.399, 0.484, 0.370)
    assert round(100 * (0.399 - 0.252) / 0.748, 1) == 19.7
    assert "by 1.5 to 11.4 points (seed 2: 48.4 against 37.0\\,\\%)" in SOL and "0.4 to 2.9 points" in SOL
    assert "the repeats lead by 0.1 to 8.3 points" in SOL
    assert "$g = (0.399 - 0.252)/0.748 = 19.7\\,\\%$, against 37.0\\,\\% measured" in SOL
