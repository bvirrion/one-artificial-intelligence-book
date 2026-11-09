"""Write the chapter's chart data: two measures of what the base model knows, per family of the suite."""
import math
import random
import statistics
from pathlib import Path

import torch
from lab.base_model import base_model
from lab.tasks import FAMILIES, make_tasks

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "post-training" / HERE.name


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    model, tok = base_model("base")
    model.eval()
    tasks = make_tasks(1200, seed=1)
    rng = random.Random(3)
    others = {f: [t.answer for t in tasks if t.family == f] for f in FAMILIES}
    wrong = [rng.choice([a for a in others[t.family] if a != t.answer]) for t in tasks]

    def measures(task, answer):
        p, a = tok.encode(f"Q: {task.prompt}\nA:"), tok.encode(" " + answer)
        logp = model(torch.tensor([p + a[:-1]]))[0].log_softmax(-1)
        last = logp[len(p) - 1]
        rank = int((last > last[a[0]]).sum()) + 1
        return rank, float(sum(logp[len(p) - 1 + i, t] for i, t in enumerate(a)))

    OUT.mkdir(parents=True, exist_ok=True)
    rows = ["x,family,rank_right,rank_wrong,choice,choice_err"]
    for x, family in enumerate(FAMILIES):
        got = [(measures(t, t.answer), measures(t, w)) for t, w in zip(tasks, wrong, strict=True) if t.family == family]
        wins = sum(r[1] > w[1] for r, w in got) / len(got)
        err = 2 * math.sqrt(wins * (1 - wins) / len(got))
        rows.append(f"{x},{family.replace('_', ' ')},{statistics.median(r[0] for r, _ in got):.1f},"
                    f"{statistics.median(w[0] for _, w in got):.1f},{wins:.3f},{err:.3f}")
    (OUT / "measures.csv").write_text("\n".join(rows) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
