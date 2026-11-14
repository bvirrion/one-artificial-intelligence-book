"""Write the chart data of ch. 14: the judge's accuracy against the pixels it sees, with debate at
4 and 6 pixels (as s01 and s03); amplified against direct answers by digits (as s05); PGR against
training length with and without the confidence loss (as s10 and s11). About four minutes with
the expert cached."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from amplify import amplify, direct, expert, right  # noqa: E402
from debate import accuracy, debate, digits, train_judge  # noqa: E402
from lab.reasoning import add_tasks  # noqa: E402
from w2s import trial  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/14-scalable-oversight"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, int) else f"{v:.4f}" for v in r)
                                  for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, x, y = digits()
    rows = []
    for k in (2, 4, 6, 8, 12):
        judge = train_judge(k)
        both = (sum(debate(judge, x, y, "honest", k)) + sum(debate(judge, x, y, "liar", k))) / (2 * len(y)) \
            if k in (4, 6) else float("nan")
        rows.append((k, accuracy(judge, x, y, k), both))
    write("judge.csv", ["pixels", "random", "debate"], rows)
    model, rows = expert(), []
    for digits_ in (2, 4, 6, 8):
        tasks = add_tasks(400, digits_, seed=7, split="test")
        rows.append((digits_, right([a for a, _ in amplify(model, tasks)], tasks), right(direct(model, tasks), tasks)))
    write("amplify.csv", ["digits", "amplified", "direct"], rows)
    rows = []
    for epochs in (10, 30, 100):
        row = [epochs]
        for alpha in (0.0, 0.5):
            pgrs = [trial(seed, epochs, alpha)["pgr"] for seed in range(5)]
            row += [sum(pgrs) / 5, min(pgrs), max(pgrs)]
        rows.append(tuple(row))
    write("pgr.csv", ["epochs", "plain", "plain_lo", "plain_hi", "conf", "conf_lo", "conf_hi"], rows)


if __name__ == "__main__":
    main()
