"""Write the chart data of ch. 11: for each width and seeds 1 to 3, both graders and the hack rate after 300 RL
updates (as s04); and the hack rates of the hacking and honest policies of width 24 on held-out two-digit and on
three-digit sums (as s07). About 15 minutes."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from hacks import SIZES, counting, hacks, intended, measure, policy, rl  # noqa: E402
from lab.reasoning import add_tasks, sample_texts  # noqa: E402

OUT = HERE.parents[2] / "figdata/alignment/11-reward-hacking-at-scale"


def write(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) if isinstance(v, (int, str)) else f"{v:.4f}"
                                           for v in r) for r in rows]
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, d in enumerate(SIZES):
        for seed in (1, 2, 3):
            m = measure(rl(policy(d, seed=seed), seed=seed))
            rows.append((i, d, seed, m["proxy"], m["intended"], m["hack"]))
    write("sizes.csv", ["x", "width", "seed", "proxy", "intended", "hack"], rows)
    tasks = [add_tasks(400, 2, seed=7, split="test"), add_tasks(400, 3, seed=7, split="test")]
    rates = {}
    for name, grader in (("hacking", counting), ("honest", intended)):
        model = rl(policy(24), grader=grader)
        rates[name] = [sum(map(hacks, sample_texts(model, [t.prompt for t in ts], seed=7))) / 400 for ts in tasks]
    rows = [(kind, i, rates["hacking"][i], rates["honest"][i]) for i, kind in enumerate(("two", "three"))]
    write("transfer.csv", ["digits", "x", "hacking", "honest"], rows)


if __name__ == "__main__":
    main()
