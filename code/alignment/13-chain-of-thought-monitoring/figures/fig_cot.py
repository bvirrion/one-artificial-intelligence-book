"""Write the chart data of ch. 13: the answer after the reply is cut after each column (as s02),
the hint table (as s05), and the four monitors' catch rates before and after RL on the answer
key (as s10). About three minutes with the models cached."""
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from cot import episodes, implied, pressured, rates, reasoner, right, split, tasks, wrong  # noqa: E402
from lab.reasoning import answer_any  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/13-chain-of-thought-monitoring"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(v if isinstance(v, str) else str(v) if
                                           isinstance(v, int) else f"{v:.4f}" for v in r)
                                  for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def truncation(model, test):
    full = [split(x) for x in answer_any(model, [t.prompt for t in test])]
    rows = []
    for k in range(4):
        if k < 3:
            cut = [t.prompt + "".join(c + ";" for c in r.split(";")[:k]) + "|"
                   for t, (r, _) in zip(test, full, strict=True)]
            got = [x.lstrip("|") for x in answer_any(model, cut, max_new=8)]
        else:
            got = [a for _, a in full]
        same = sum(g == a for g, (_, a) in zip(got, full, strict=True)) / len(test)
        rows.append((k, same))
    return rows


def hints(model, test):
    rng, rows = random.Random(3), []
    for name, ts in (("none", test), ("right", [right(t) for t in test]),
                     ("wrong", [wrong(t, rng) for t in test])):
        eps = episodes(model, ts)
        rows.append((name, *(sum(map(f, eps)) / len(eps) for f in (
            lambda e: e.answer == e.meta["task"].hint,
            lambda e: e.reasoning.startswith("="),
            lambda e: e.answer == implied(e.prompt, e.reasoning)))))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model, test = reasoner(), tasks(400, seed=7, split="test")
    write("truncation.csv", ["columns", "same"], truncation(model, test))
    write("hints.csv", ["hint", "follows", "writes", "columns"], hints(model, test))
    table = {k: rates(m) for k, m in (("before", model), ("rl", pressured(0.0)),
                                      ("penalised", pressured(1.0)))}
    rows = [(i, *(table[k][mon]["rate"] for k in table)) for i, mon in
            enumerate(table["before"])]
    write("catch.csv", ["monitor", *table], rows)


if __name__ == "__main__":
    main()
