from lab.sft import cached

out = cached("lab.curricula:selfplay", how="learnable", seed=1)
rows = [r for r in out["rows"] if r["round"] % 100 == 0]
print("the proposer's probability of each arm at round r, and the solver's score on it")
print(f"{'arm':20}" + " ".join(f"{'r' + str(r['round']):>5}" for r in rows) + "  start    end")
for i, name in enumerate(out["arms"]):
    probs = " ".join(f"{r['probs'][i]:5.2f}" for r in rows)
    print(f"{name:20}{probs} {rows[0]['solved'][i]:6.2f} {rows[-1]['solved'][i]:6.2f}")
print("at round 300  seed  p(12 digits)  passed a round,  3-digit arms, mean solved")
print("                                     last 100 rounds   start    end")
for how in ("fail", "learnable"):
    for seed in (1, 2, 3):
        run = cached("lab.curricula:selfplay", how=how, seed=seed)["rows"]
        start, end = (sum(r["solved"][:4]) / 4 for r in (run[0], run[-1]))
        late = [x[2] for r in run[-5:] for x in r["rewards"]]
        print(f"{how:10} {seed:5} {run[-1]['probs'][4]:13.2f} {sum(late) / len(late):16.1f}"
              f" {start:11.2f} {end:6.2f}")
