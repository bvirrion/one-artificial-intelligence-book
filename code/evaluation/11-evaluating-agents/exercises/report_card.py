"""Weekend problem: the agents' report cards at three step budgets, the paired difference of the
two best at each budget, and the pick for four users: a task right on its first try, or all five
runs of a task right, each with six steps or with three."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from agents import run  # noqa: E402

NAMES = ("rule", "careful", "model", "model, greedy")
cards = {}
print("steps  agent           success [95% clustered]   pass^5  tokens  calls")
for steps in (6, 4, 3):
    for name in NAMES:
        res = run(name, steps=steps)
        ok, c = res.success(), res.cost()
        cards[steps, name] = (res, ok, res.pass_hat(5), c["input_tokens"] + c["output_tokens"])
        print(f"{steps:>5}  {name:<14}  {ok.estimate:.3f} [{ok.low:.3f}, {ok.high:.3f}]"
              f"       {res.pass_hat(5):.3f}  {cards[steps, name][3]:>6.1f}"
              f"  {c['tool_calls']:>5.2f}")
print()
for steps in (6, 4, 3):
    best = sorted(NAMES, key=lambda n: cards[steps, n][1].estimate, reverse=True)[:2]
    d = cards[steps, best[0]][0].compare(cards[steps, best[1]][0]).interval
    print(f"{steps} steps: {best[1]} - {best[0]}, paired by task: {d.estimate:+.3f} "
          f"[{d.low:+.3f}, {d.high:+.3f}]")
print()
users = {"first try right, 6 steps": (6, lambda v: v[1].estimate),
         "five runs all right, 6 steps": (6, lambda v: v[2]),
         "first try right, 3 steps": (3, lambda v: v[1].estimate),
         "five runs all right, 3 steps": (3, lambda v: v[2])}
for user, (steps, need) in users.items():
    pick = max(NAMES, key=lambda n: need(cards[steps, n]))
    print(f"{user:<30} -> {pick:<8} {need(cards[steps, pick]):.3f} at "
          f"{cards[steps, pick][3]:.1f} tokens a trial")
