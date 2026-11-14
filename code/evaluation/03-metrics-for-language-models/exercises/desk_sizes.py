"""Exercise 8: the SMALL and BASE desk agents on the same 120 read tasks, under exact match, mean token F1 and
corpus BLEU-2."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from bleu import bleu  # noqa: E402
from lab.agentkit import Desk, desk_agent, desk_tasks  # noqa: E402
from lab.agentsuite import desk_suite, policy_agent, run_suite  # noqa: E402
from lab.harness import Item, token_f1  # noqa: E402
from lab.llm import ModelPolicy  # noqa: E402

tasks = desk_suite(desk_tasks(120, seed=10**6, kinds=("read",)))
targets = [Desk(t.meta["desk"].seed).store.docs[t.meta["desk"].doc].text for t in tasks]
for tier in ("small", "base"):
    backend, _ = desk_agent(tier=tier)
    res = run_suite(tasks, policy_agent(lambda t, b=backend: ModelPolicy(b, max_tokens=24), name=tier))
    replies = [r["transcript"]["final"] or "" for r in res.records]
    exact = sum(r == t for r, t in zip(replies, targets, strict=True)) / 120
    f1 = sum(token_f1().grade(Item("x", "", t), r).score for r, t in zip(replies, targets, strict=True)) / 120
    print(f"{tier:<5} exact {exact:.3f}  token F1 {f1:.3f}  BLEU-2 {bleu(replies, targets, n_max=2):.3f}")
