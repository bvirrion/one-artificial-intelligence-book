"""Write the chapter's chart data: perplexity against order, copying against order, and the bigram table."""
import csv
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "exercises"))
from counting import fit, load, perplexity  # noqa: E402

OUT = HERE.parents[2] / "figdata" / "language-models" / HERE.name


def write(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, alphabet = load()
    v = len(alphabet)
    rows = []
    for n in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20):
        fitted = fit(train, n)
        rows.append([n, f"{perplexity(train, n, fitted, 0, v):.4f}", f"{perplexity(val, n, fitted, 0.1, v):.4f}"])
    copy_rows = []
    seen = {train[i : i + 30] for i in range(len(train) - 30)}
    rng = random.Random(1)  # the same generator, in the same order, as the step of this chapter
    for n in (3, 5, 6, 8, 10, 12, 16, 20):
        fitted = fit(train, n)
        out = train[1000 : 1000 + n - 1]
        for _ in range(3000):
            following = fitted[0][out[len(out) - n + 1 :]]
            out += rng.choices(list(following), weights=following.values())[0]
        windows = [out[i : i + 30] for i in range(len(out) - 30)]
        copy_rows.append([n, f"{sum(w in seen for w in windows) / len(windows):.4f}"])
    write("orders.csv", ["n", "train", "val"], rows)
    write("copied.csv", ["n", "copied"], copy_rows)
    top = [c for c, _ in Counter(train).most_common(27)]
    print("top 27:", ascii(top))
    table = {a: Counter() for a in top}
    for a, b in zip(train, train[1:], strict=False):
        if a in table:
            table[a][b] += 1
    grid = []
    for y, a in enumerate(top):
        total = sum(table[a].values())
        for x, b in enumerate(top):
            grid.append([x, y, f"{table[a][b] / total:.4f}"])
    write("bigram.csv", ["x", "y", "p"], grid)


if __name__ == "__main__":
    main()
