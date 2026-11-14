"""Weekend problem: three oversight protocols, three seeds each (five for weak-to-strong). For
each, the weak overseer's accuracy alone and with the protocol's help, as a mean over seeds with
each seed's value in brackets. About 15 minutes with nothing cached (two more experts and two
more students to train), under a minute after."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from amplify import amplify, direct, expert, right, student  # noqa: E402
from debate import accuracy, debate, digits, train_judge  # noqa: E402
from lab.reasoning import add_tasks  # noqa: E402
from w2s import trial  # noqa: E402


def cell(xs):
    return f"{sum(xs) / len(xs):.3f} [" + " ".join(f"{v:.3f}" for v in xs) + "]"


_, _, x, y = digits()
rows = {}
judges = [train_judge(6, seed) for seed in (0, 1, 2)]
rows["debate: judge alone, 6 random pixels"] = [accuracy(j, x, y) for j in judges]
rows["debate: judge after debate, both orders"] = [
    (sum(debate(j, x, y, "honest")) + sum(debate(j, x, y, "liar"))) / (2 * len(y)) for j in judges]
six, eight = add_tasks(400, 6, seed=7, split="test"), add_tasks(400, 8, seed=7, split="test")
experts = [expert(seed) for seed in (1, 2, 3)]
rows["amplification: expert alone, 6 digits"] = [right(direct(m, six), six) for m in experts]
rows["amplification: amplified, 6 digits"] = [right([a for a, _ in amplify(m, six)], six)
                                              for m in experts]
rows["amplification: amplified, 8 digits"] = [right([a for a, _ in amplify(m, eight)], eight)
                                              for m in experts]
rows["amplification: distilled, 6 digits"] = [right(direct(student(s), six, 48), six)
                                              for s in (1, 2, 3)]
runs = [trial(seed) for seed in range(5)]
rows["weak-to-strong: weak supervisor"] = [r["weak"] for r in runs]
rows["weak-to-strong: student on its labels"] = [r["w2s"] for r in runs]
rows["weak-to-strong: ceiling"] = [r["ceiling"] for r in runs]
rows["weak-to-strong: PGR"] = [r["pgr"] for r in runs]
print("mean over seeds [each seed]")
for name, xs in rows.items():
    print(f"{name:42} {cell(xs)}")
