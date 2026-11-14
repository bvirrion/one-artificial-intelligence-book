from agents import run

print("agent          pass@1  pass@5  pass^5   tasks passed 5 of 5 / 0 of 5")
for name in ("oracle", "rule", "careful", "model", "model, greedy"):
    res = run(name)
    wins = {t: 0 for t in res.per_task()}
    for r in res.records:
        wins[r["task"]] += r["passed"]
    full, none = sum(w == 5 for w in wins.values()), sum(w == 0 for w in wins.values())
    print(f"{name:<14} {res.pass_at(1):.3f}   {res.pass_at(5):.3f}   {res.pass_hat(5):.3f}"
          f"   {full:>11} / {none}")
res = run("model")
hats = " ".join(f"{res.pass_hat(k):.3f}" for k in range(1, 6))
print("model, pass^k for k = 1 to 5:", hats)
