"""Write the chart data of ch. 15 from the cached runs: score against digits for both styles on three seeds
(s10's budget), where wrong replies first go wrong (s07), and the held-out score of both styles on three seeds
against updates, padded ids and laptop seconds, the seconds from s04's measured cost per update."""
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name

from lab.reasoning import add_tasks, answer_all, grade_add, score, trained  # noqa: E402
from lab.sft import cached  # noqa: E402
from s07_first_wrong import first_wrong_column, first_wrong_digit  # noqa: E402


def write(name, header, rows):
    (OUT / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf8")


def lengths():
    rows = []
    for digits in (2, 3, 4, 5, 6):
        test, cells = add_tasks(400, digits, seed=7, split="test"), []
        for style in ("direct", "worked"):
            runs = [trained(style, digits, None, s, 96, tokens=2_400_000) for s in (1, 2, 3)]
            low, mid, high = sorted(score(m, test) for m in runs)
            cells += [f"{mid:.4f}", f"{mid - low:.4f}", f"{high - mid:.4f}"]
        rows.append(",".join([str(digits), *cells]))
    write("lengths.csv", "digits,direct,direct_lo,direct_hi,worked,worked_lo,worked_hi", rows)


def wrong():
    test = add_tasks(2000, 4, seed=11, split="test")
    found = {}
    for style, updates, where in (("worked", 1500, first_wrong_column), ("direct", 14000, first_wrong_digit)):
        texts = answer_all(trained(style, 4, updates), [t.prompt for t in test])
        found[style] = Counter(where(t, x) for t, x in zip(test, texts, strict=True) if not grade_add(t, x))
    write("wrong.csv", "place,worked,direct", [f"{i},{found['worked'][i]},{found['direct'][i]}" for i in range(1, 6)])


def curves():
    text = (HERE / "outputs" / "s04_price.txt").read_text(encoding="utf8")
    ms = dict(re.findall(r"(\w+): ([\d.]+) ms per update", text))
    for style, updates in (("direct", 6000), ("worked", 2500)):
        runs = [cached("lab.reasoning:learning_curve", style=style, digits=4, updates=updates, seed=s)["curve"]
                for s in (1, 2, 3)]
        rows = []
        for r1, r2, r3 in zip(*runs, strict=True):
            seconds = r1["updates"] * float(ms[style]) / 1000
            rows.append(f"{r1['updates']},{r1['tokens'] / 1e6:.4f},{seconds:.2f},"
                        f"{r1['score']:.4f},{r2['score']:.4f},{r3['score']:.4f}")
        write(f"curves_{style}.csv", "updates,mids,seconds,s1,s2,s3", rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    lengths()
    wrong()
    curves()
