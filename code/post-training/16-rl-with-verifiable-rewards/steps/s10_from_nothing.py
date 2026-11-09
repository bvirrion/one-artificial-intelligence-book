from lab.sft import cached

starts = (("an untrained model", dict(start="random", sft=1500)),
          ("a seed of 250 SFT updates", dict(sft=250)))
for name, kw in starts:
    print(f"RL from {name}, 3 digits, 200 updates of 64 replies:")
    for s in (1, 2, 3):
        run = cached("lab.reasoning:rlvr_trial", digits=3, seed=s, **kw)
        paid = [r["update"] for r in run["rows"] if r["reward"] > 0]
        right = round(sum(r["reward"] * 64 for r in run["rows"]))
        print(f"   seed {s}: {right:2d} right replies of 12,800, in {len(paid):2d} updates"
              f" (first: {paid[0] if paid else '-'});"
              f" score {run['points'][0]['sampled']:.3f}->{run['points'][-1]['sampled']:.3f}")
