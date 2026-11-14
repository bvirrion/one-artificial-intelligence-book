"""Write the chart data of ch. 3: the desk agent's 120 replies under five graders, exact match and the share of
digits right at every checkpoint of the addition model, and pass@k against k, estimator and plug-in."""
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE / "steps"))
from family import CHECKPOINTS, digit_share, model_at  # noqa: E402
from lab import reasoning as R  # noqa: E402
from lab.agentkit import Desk, desk_agent, desk_tasks  # noqa: E402
from lab.agentsuite import desk_suite, policy_agent, run_suite  # noqa: E402
from lab.harness import Item, contains, exact, normalised, token_f1  # noqa: E402
from lab.llm import ModelPolicy  # noqa: E402
from lab.pocket import pocket_batch  # noqa: E402

OUT = ROOT / "figdata/evaluation/03-metrics-for-language-models"
OUT.mkdir(parents=True, exist_ok=True)

# 1. Five graders on the desk agent's replies (s01).
backend, _ = desk_agent()
tasks = desk_suite(desk_tasks(120, seed=10**6, kinds=("read",)))
res = run_suite(tasks, policy_agent(lambda t: ModelPolicy(backend, max_tokens=24), name="desk"))
items = [Item(t.id, t.instruction, Desk(t.meta["desk"].seed).store.docs[t.meta["desk"].doc].text) for t in tasks]
replies = [r["transcript"]["final"] or "" for r in res.records]
rows = []
for i, (label, g) in enumerate([("exact", exact()), ("normalised", normalised()), ("contains", contains()),
                                ("F1 = 1", token_f1(1.0)), ("F1 >= 0.5", token_f1(0.5))]):
    grades = [g.grade(it, x) for it, x in zip(items, replies, strict=True)]
    rows.append(f"{i},{label},{sum(x.passed for x in grades) / 120:.4f},{sum(x.score for x in grades) / 120:.4f}")
(OUT / "graders.csv").write_text("i,grader,passed,mean\n" + "\n".join(rows) + "\n", encoding="utf8")

# 2. Every checkpoint (s12, s13).
add = R.add_tasks(400, 4, seed=7, split="test")
x, y = pocket_batch(R.TOK, [(t.prompt, t.answer) for t in add])
length = sum(len(t.answer) for t in add) / len(add)
rows = []
for update in CHECKPOINTS:
    model = model_at(update)
    out = R.answer_all(model, [t.prompt for t in add], max_new=8)
    em = sum(map(R.grade_add, add, out)) / len(add)
    p = sum(map(digit_share, out, [t.answer for t in add])) / len(add)
    with torch.no_grad():
        logp = -torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100)
    rows.append(f"{update},{em:.4f},{p:.4f},{p ** length:.4f},{logp.item():.4f}")
(OUT / "jump.csv").write_text("updates,exact,digits,independent,logp\n" + "\n".join(rows) + "\n", encoding="utf8")

# 3. pass@k against k (s09, s10).
model = model_at(1000)
add = R.add_tasks(200, 4, seed=7, split="test")
n = 20
texts = R.sample_texts(model, [t.prompt for t in add], k=n, temperature=1.0, seed=0)
right = [[R.grade_add(t, s) for s in texts[i * n:(i + 1) * n]] for i, t in enumerate(add)]
rows = []
for k in range(1, n + 1):
    est = sum(1 - math.comb(n - sum(r), k) / math.comb(n, k) for r in right) / len(add)
    plug = sum(1 - (1 - sum(r) / n) ** k for r in right) / len(add)
    runs = [sum(1 - (1 - sum(r[s:s + 5]) / 5) ** k for r in right) / len(add) for s in range(0, n, 5)]
    few = "" if k > 5 else f"{sum(runs) / len(runs):.4f}"
    rows.append(f"{k},{est:.4f},{plug:.4f},{few}")
(OUT / "passk.csv").write_text("k,estimator,plugin20,plugin5\n" + "\n".join(rows) + "\n", encoding="utf8")
