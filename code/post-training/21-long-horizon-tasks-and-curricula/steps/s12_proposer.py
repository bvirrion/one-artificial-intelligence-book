from lab.sft import cached

out = cached("lab.curricula:selfplay", how="fail", seed=1)
rows = [r for r in out["rows"] if r["round"] % 100 == 0]
print("the proposer's probability of each arm at round r, and the solver's score on it")
print(f"{'arm':20}" + " ".join(f"{'r' + str(r['round']):>5}" for r in rows) + "  start    end")
for i, name in enumerate(out["arms"]):
    probs = " ".join(f"{r['probs'][i]:5.2f}" for r in rows)
    print(f"{name:20}{probs} {rows[0]['solved'][i]:6.2f} {rows[-1]['solved'][i]:6.2f}")
late = [x for r in out["rows"][-5:] for x in r["rewards"]]
print(f"last 100 rounds: proposer's reward {sum(x[1] for x in late) / len(late):.2f},"
      f" replies passed {sum(x[2] for x in late) / len(late):.1f} of 64 a round")
