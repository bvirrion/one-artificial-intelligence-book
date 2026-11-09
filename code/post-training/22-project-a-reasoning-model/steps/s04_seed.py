from lab.sft import cached

for seed in (1, 2, 3):
    run = cached("lab.reasoner:project", seed=seed)  # stage 1: 1,200 SFT steps of 16 sums
    loss = " ".join(f"{x:.2f}" for x in run["sft_loss"][::3])
    p = run["points"][0]
    print(f"seed {seed}: SFT loss by 300 steps {loss}; greedy {p['greedy']:.2f}, sampled"
          f" {p['sampled']:.2f}, worked share {p['share']:.2f}")
none = cached("lab.reasoner:project", seed=1, sft=0, updates=50)  # no stage 1
p, q = none["points"][0], none["points"][-1]
print(f"no seed: sampled {p['sampled']:.2f} at update 0, {q['sampled']:.2f} at {q['update']};"
      f" reward {q['reward']:.2f}, groups all equal {q['zero_adv']:.2f},"
      f" norm {q['grad_norm']:.2f}")
print("no seed, a sampled reply:", p["replies"][0])
