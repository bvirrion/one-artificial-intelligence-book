"""Data for chapter 9's distractor chart, measured: READER's accuracy on 200 fresh towns for
each number of other passages, 0 to 7, with the right passage first, in the middle or last
(the cases of s04, at every count)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata" / "agents" / HERE.name


def main():
    sys.path.insert(0, str(HERE / "steps"))
    from cases import cases
    from lab.reader import answer_many, load

    model, _ = load()
    rows = ["others,first,middle,last"]
    for d in range(8):
        row = []
        for at in (1, d // 2 + 1, d + 1):
            batch = cases("fresh", 200, seed=40 + d, distractors=d, at=at)
            replies = answer_many(model, [(f.question(), t) for f, t in batch])
            row.append(sum(r.text == f.value for r, (f, _) in
                           zip(replies, batch, strict=True)) / 200)
        rows.append(f"{d}," + ",".join(f"{x:.3f}" for x in row))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "distractors.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
